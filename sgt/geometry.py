"""Padding and disparity warping with the released model sampling convention."""

import torch
import torch.nn.functional as F

class Padder:
    """Symmetric zero padding after image normalization."""

    def __init__(self, dims, factor=16):
        self.ht, self.wd = dims[-2:]
        pad_ht = ((self.ht - 1) // factor + 1) * factor - self.ht
        pad_wd = ((self.wd - 1) // factor + 1) * factor - self.wd
        self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, pad_ht // 2, pad_ht - pad_ht // 2]

    def pad(self, x):
        return F.pad(x, self._pad, mode='constant', value=0)

    def unpad(self, x):
        ht, wd = x.shape[-2:]
        c = [self._pad[2], ht - self._pad[3], self._pad[0], wd - self._pad[1]]
        return x[..., c[0]:c[1], c[2]:c[3]]

def normalize_coords(grid):
    assert grid.size(1) == 2
    h, w = grid.size()[2:]
    grid[:, 0, :, :] = 2 * (grid[:, 0, :, :].clone() / (w - 1)) - 1
    grid[:, 1, :, :] = 2 * (grid[:, 1, :, :].clone() / (h - 1)) - 1
    grid = grid.permute((0, 2, 3, 1))
    return grid

def meshgrid(img):
    b, _, h, w = img.size()
    x_range = torch.arange(0, w).view(1, 1, w).expand(1, h, w).type_as(img)
    y_range = torch.arange(0, h).view(1, h, 1).expand(1, h, w).type_as(img)
    grid = torch.cat((x_range, y_range), dim=0)
    grid = grid.unsqueeze(0).expand(b, 2, h, w)
    return grid

def disp_warp(feature, disp, padding_mode='border'):
    # The released checkpoint was trained with this coordinate normalization
    # and align_corners=False. Preserve both for matching inference results.
    grid = meshgrid(feature)
    offset = torch.cat((-disp, torch.zeros_like(disp)), dim=1)
    sample_grid = grid + offset
    sample_grid = normalize_coords(sample_grid)
    warped_feature = F.grid_sample(
        feature, sample_grid, mode='bilinear',
        padding_mode=padding_mode, align_corners=False,
    )
    return warped_feature
