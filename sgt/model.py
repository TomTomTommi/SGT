"""SGT inference architecture."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from timm.layers import Mlp
from torchvision.transforms.functional import normalize

from .encoder import StereoEncoder
from .geometry import Padder, disp_warp
from .layers import LayerNorm2d
from .transformer import StereoTransformer


class SMoLHead(nn.Module):
    """Simplified Mixture-of-Laplace head (paper Section 3.2).

    Predict the relative mixture logit and log scale after channel-wise
    normalization. Pack them in the checkpoint's four-channel output format.
    """
    def __init__(self, channels):
        super().__init__()
        self.input_norm = LayerNorm2d(channels)
        self.mlp = Mlp(channels, channels, 2, use_conv=True)

    def forward(self, features):
        relative_logit, log_scale = self.mlp(self.input_norm(features)).split(1, dim=1)
        half_logit = 0.5 * relative_logit
        return torch.cat((half_logit, -half_logit, log_scale, torch.zeros_like(log_scale)), dim=1)


class SGT(nn.Module):
    """Predict left-view disparity in pixels from rectified RGB stereo pairs.

    Inputs are matching Bx3xHxW tensors in the 0–255 range. The architecture is
    fixed to the released model: 81 initialization bins over [0, 800] and
    four refinement steps. Constructing SGT does not load or download weights;
    use ``SGT.from_pretrained`` for inference with a trained model.
    """

    def __init__(self):
        super().__init__()
        self.factor = 16
        self.iters = 4
        self.n_bins = 81
        self.max_disp = 800
        self.encoder = StereoEncoder()
        channels = self.encoder.output_dim
        self.prop_decoder = StereoTransformer("small", channels)
        self.prop_proj = Mlp(2 * channels, channels, channels, use_conv=True)
        self.delta_decoder = StereoTransformer("large", channels)
        self.delta_proj = Mlp(3 * channels + 1, channels, channels, use_conv=True)
        self.delta_dist_head = SMoLHead(channels)
        self.delta_disp_head = Mlp(channels, channels, 1, use_conv=True)
        self.prop_bins_head = Mlp(channels, channels, self.n_bins, use_conv=True)

    @classmethod
    def from_pretrained(cls, checkpoint, device="cpu"):
        """Strictly load a tensor checkpoint and return an evaluation model.

        Accepts a state dictionary, or a ``model`` / ``state_dict`` wrapper,
        with optional ``module.`` prefixes. Loading never enables pickle code
        execution. Original training snapshots should be exported to tensors.
        """
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SGT checkpoint not found: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, Mapping):
            state = state.get("model", state.get("state_dict", state))
        if not isinstance(state, Mapping) or not state or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
        ):
            raise ValueError("Expected an SGT tensor state dictionary.")
        if all(k.startswith("module.") for k in state):
            state = {k[len("module."):]: v for k, v in state.items()}
        # Avoid allocating and initializing a second 2.85 GB set of weights.
        with torch.device("meta"):
            model = cls()
        model.load_state_dict(state, strict=True, assign=True)
        return model.to(device).eval()

    @staticmethod
    def _normalize(image):
        return normalize(image / 255.0, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).contiguous()

    def forward(self, left, right, *, return_intermediates=False):
        """Return BxHxW disparity, or the prediction stages when requested."""
        if left.ndim != 4 or left.shape[1] != 3 or left.shape != right.shape:
            raise ValueError("Left and right images must have matching Bx3xHxW shapes.")
        if left.shape[0] < 1 or min(left.shape[-2:]) < 17:
            raise ValueError("Images must have a nonempty batch and dimensions of at least 17 pixels.")
        if left.device != right.device:
            raise ValueError("Left and right images must be on the same device.")
        if left.dtype != right.dtype:
            raise ValueError("Left and right images must have the same dtype.")
        left, right = self._normalize(left.float()), self._normalize(right.float())
        padder = Padder(left.shape, factor=self.factor)
        left, right = padder.pad(left), padder.pad(right)
        fmap1, fmap2, hidden = self.encoder(torch.stack([left, right], dim=1))
        bins = torch.linspace(0, self.max_disp, self.n_bins, device=fmap1.device,
                              dtype=fmap1.dtype).view(1, self.n_bins, 1, 1)
        initial = self.prop_decoder(self.prop_proj(torch.cat([fmap1, fmap2], dim=1)))
        logits = self.prop_bins_head(initial)
        disparity = torch.sum(F.softmax(logits, dim=1) * bins, dim=1, keepdim=True)
        predictions, information = [], []
        for _ in range(self.iters):
            disparity = disparity.detach()
            warped = disp_warp(fmap2, disparity, padding_mode="zeros")
            hidden = self.delta_decoder(self.delta_proj(
                torch.cat([fmap1, warped, hidden, disparity], dim=1)
            ))
            disparity = disparity + self.delta_disp_head(hidden)
            if return_intermediates:
                predictions.append(padder.unpad(disparity))
                information.append(padder.unpad(self.delta_dist_head(hidden)))
        final = padder.unpad(disparity).squeeze(1)
        if return_intermediates:
            return {"disp_pred": final, "init": padder.unpad(logits),
                    "delta_disp_preds": predictions, "delta_info_preds": information}
        return final
