"""Residual convolution and channel normalization layers."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualConv(nn.Module):

    def __init__(self, inp, oup, k=3, s=1, act_layer=nn.SiLU, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        self.conv = nn.Sequential(
            norm_layer(inp),
            act_layer(inplace=True),
            nn.Conv2d(inp, oup, kernel_size=k, stride=s, padding=k // 2, bias=True),
            norm_layer(oup),
            act_layer(inplace=True),
            nn.Conv2d(oup, oup, kernel_size=k, stride=1, padding=k // 2, bias=True),
        )
        if inp != oup or s != 1:
            self.skip_conv = nn.Conv2d(inp, oup, kernel_size=1, stride=s, padding=0, bias=True)
        else:
            self.skip_conv = nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.skip_conv(x)

class LayerNorm2d(nn.Module):
    """Layer normalization over channels for an NCHW feature map."""

    def __init__(self, channels, eps=1e-06):
        super().__init__()
        self.channels = int(channels)
        self.weight = nn.Parameter(torch.ones(self.channels))
        self.bias = nn.Parameter(torch.zeros(self.channels))
        self.eps = float(eps)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f'LayerNorm2d expected NCHW input with {self.channels} channels, got {tuple(x.shape)}.')
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.channels,), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)
