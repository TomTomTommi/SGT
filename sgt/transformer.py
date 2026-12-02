"""Transformer decoder used for initialization and recurrent refinement."""

import timm
import torch
import torch.nn as nn
from einops import rearrange
from timm.layers import Mlp

from .dpt import ProjFeats, UpsampleFeats
from .layers import ResidualConv


class StereoTransformer(nn.Module):
    def __init__(self, architecture, input_dim=128):
        super().__init__()
        name, dim = {
            "small": ("vit_small_patch16_224", 384),
            "large": ("vit_large_patch16_224", 1024),
        }[architecture]
        # The complete SGT checkpoint includes these weights. Never download
        # classification weights during construction or inference.
        self.blks = timm.create_model(name, pretrained=False).blocks
        self.idx = [(i + 1) * len(self.blks) // 4 - 1 for i in range(4)]
        channels = [dim // 8, dim // 4, dim // 2, dim]
        self.init = Mlp(input_dim, input_dim, channels[0], use_conv=True)
        self.patch_embed = nn.Sequential(*[
            ResidualConv(channels[i], channels[i + 1], s=2) for i in range(3)
        ])
        self.res_convs = nn.Sequential(*[
            ResidualConv(channels[0], channels[0]) for _ in range(4)
        ])
        self.proj = ProjFeats(dim, channels, lvl=-3)
        self.upsample = UpsampleFeats(channels[0], channels)
        self.final_mlp = Mlp(2 * channels[0] + input_dim, input_dim, input_dim, use_conv=True)

    def forward(self, inputs):
        local = self.init(inputs)
        tokens = self.patch_embed(local)
        h, w = tokens.shape[-2:]
        tokens = rearrange(tokens, "b c h w -> b (h w) c")
        features = []
        for i, block in enumerate(self.blks):
            tokens = block(tokens)
            if i in self.idx:
                features.append(rearrange(tokens, "b (h w) c -> b c h w", h=h, w=w))
        features = self.upsample(self.proj(features))
        local = self.res_convs(local)
        return self.final_mlp(torch.cat([features[0], local, inputs], dim=1))
