"""Stereo features from the released Depth Anything V2 large backbone."""

import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .backbone.dinov2 import DINOv2
from .dpt import ProjFeats, UpsampleFeats


class StereoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DINOv2("vitl")
        self.idx = [5, 11, 17, 23]
        self.output_dim = 128
        channels = [128, 256, 512, 1024]
        self.fmap_proj = ProjFeats(1024, channels, lvl=-4)
        self.fmap_upsample = UpsampleFeats(self.output_dim, channels)
        self.hidden_proj = ProjFeats(2048, channels, lvl=-4)
        self.hidden_upsample = UpsampleFeats(self.output_dim, channels)

    def forward(self, images):
        batch, views, channels, height, width = images.shape
        h, w = height // 16, width // 16
        images = images.reshape(batch * views, channels, height, width)
        images = F.interpolate(images, (h * 14, w * 14), mode="bilinear", align_corners=True)
        features = self.encoder.get_intermediate_layers(
            images, self.idx, return_class_token=True
        )
        stereo = [rearrange(x[0], "bn (h w) c -> bn c h w", h=h, w=w) for x in features]
        stereo = self.fmap_upsample(self.fmap_proj(stereo))[0]
        stereo = rearrange(stereo, "(b n) c h w -> b n c h w", n=2)
        hidden = [rearrange(x[0], "(b n) (h w) c -> b (n c) h w", n=2, h=h, w=w)
                  for x in features]
        hidden = self.hidden_upsample(self.hidden_proj(hidden))[0]
        return stereo[:, 0], stereo[:, 1], hidden
