"""Projection and fusion of multiscale transformer features."""

import torch.nn as nn
import torch.nn.functional as F

from .layers import ResidualConv


class FeatureFusionBlock(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, kernel_size=1)
        # Preserve the checkpoint's parameter names.
        self.resConfUnit1 = ResidualConv(features, features)
        self.resConfUnit2 = ResidualConv(features, features)
        self.skip_add = nn.quantized.FloatFunctional()

    def forward(self, x, skip=None, *, size):
        if skip is not None:
            x = self.skip_add.add(x, self.resConfUnit1(skip))
        x = self.resConfUnit2(x)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(x)


class ProjFeats(nn.Module):
    def __init__(self, in_channels, out_channels, lvl):
        super().__init__()
        self.projects = nn.ModuleList([
            nn.Conv2d(in_channels, channels, kernel_size=1)
            for channels in out_channels
        ])
        self.resize_layers = nn.ModuleList()
        for i, channels in enumerate(out_channels):
            exponent = i + lvl
            stride = 2 ** abs(exponent)
            layer = nn.ConvTranspose2d if exponent < 0 else nn.Conv2d
            self.resize_layers.append(
                layer(channels, channels, kernel_size=stride, stride=stride)
            )

    def forward(self, features):
        return [resize(project(x)) for x, project, resize in
                zip(features, self.projects, self.resize_layers)]


class UpsampleFeats(nn.Module):
    def __init__(self, features, out_channels):
        super().__init__()
        self.scratch = nn.ModuleList([
            nn.Conv2d(channels, features, kernel_size=3, padding=1, bias=False)
            for channels in out_channels
        ])
        self.refine = nn.ModuleList([
            FeatureFusionBlock(features) for _ in out_channels
        ])

    def forward(self, features):
        output = [layer(x) for layer, x in zip(self.scratch, features)]
        for i in range(len(output) - 1, -1, -1):
            size = output[i].shape[-2:]
            skip = None
            if i + 1 < len(output):
                skip = output[i + 1]
                if skip.shape[-2:] != size:
                    skip = F.interpolate(skip, size=size, mode="bilinear", align_corners=True)
            output[i] = self.refine[i](output[i], skip, size=size)
        return output
