"""Reuse the tuned CIConv-W and aligned support mask from the SGR structure probe."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class TunedCIConvW(nn.Module):
    def __init__(self):
        super().__init__()
        sigma = 2 ** 1.4
        self.radius = math.ceil(3 * sigma + 0.5)
        self.register_buffer('color', torch.tensor(((0.06, 0.63, 0.27), (0.30, 0.04, -0.35),
                                                    (0.34, -0.60, 0.17))), persistent=False)
        x = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        gaussian = (-0.5 * (x / sigma).square()).exp()
        gaussian /= gaussian.sum()
        derivative = -x * gaussian
        derivative /= derivative.abs().sum()
        self.register_buffer('gaussian', gaussian.view(1, 1, 1, -1), persistent=False)
        self.register_buffer('derivative', derivative.view(1, 1, 1, -1), persistent=False)

    @torch.no_grad()
    def forward(self, rgb, valid):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            # SG-LLIE's extractor passes OpenCV BGR to the Gaussian color model.
            rgb = rgb.float().masked_fill(~valid, 0)
            colors = torch.einsum('ij,bjhw->bihw', self.color, rgb[:, [2, 1, 0]])
            images = colors.flatten(0, 1).unsqueeze(1)
            g, d, r = self.gaussian, self.derivative, self.radius
            smooth_y = F.conv2d(images, g.transpose(-1, -2), padding=(r, 0))
            grad_y = F.conv2d(images, d.transpose(-1, -2), padding=(r, 0))
            smooth = F.conv2d(smooth_y, g, padding=(0, r)).reshape_as(colors)[:, :1]
            gx = F.conv2d(smooth_y, d, padding=(0, r)).reshape_as(colors)
            gy = F.conv2d(grad_y, g, padding=(0, r)).reshape_as(colors)
            intensity = smooth + 0.003
            response = (((gx / intensity).square() + (gy / intensity).square()).sum(1, keepdim=True) + 1e-5).log()
            support = F.max_pool2d((~valid).float(), 2 * r + 1, stride=1, padding=r) == 0
            count = support.sum((-2, -1), keepdim=True).clamp_min(1)
            mean = (response * support).sum((-2, -1), keepdim=True) / count
            variance = ((response - mean).square() * support).sum((-2, -1), keepdim=True) / count
            return ((response - mean) * (variance + 1e-5).rsqrt()).masked_fill(~support, 0)


class StructureEncoder(nn.Module):
    def __init__(self, patch_embed, cfg):
        super().__init__()
        options = cfg.SGCA
        kernel = patch_embed.patch_size
        stride = patch_embed.proj.stride
        if patch_embed.stem_conv:
            stride = tuple(a * b for a, b in zip(stride, patch_embed.conv[0].stride))
        self.grid = (patch_embed.num_y, patch_embed.num_x)
        expected = tuple((size - k) // s + 1 for size, k, s in zip(patch_embed.img_size, kernel, stride))
        if expected != self.grid:
            raise ValueError('The effective SSL stem stride differs from the configured patch grid.')
        self.rgb_only = options.KV_SOURCE == 'rgb'
        self.structure_embed = nn.Conv2d(1, options.STRUCTURE_DIM, kernel, stride=stride)
        self.prior = None if self.rgb_only else TunedCIConvW()
        self.register_buffer('mean', torch.tensor(cfg.INPUT.PIXEL_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(cfg.INPUT.PIXEL_STD).view(1, 3, 1, 1), persistent=False)
        permutation = None
        if options.SHUFFLE_STRUCTURE:
            permutation = torch.randperm(self.grid[0] * self.grid[1],
                                         generator=torch.Generator().manual_seed(options.SHUFFLE_SEED))
        self.register_buffer('permutation', permutation, persistent=False)

    def structure_map(self, images):
        if images.shape[1] == 7:
            rgb, valid = images[:, 3:6], images[:, 6:7].bool()
        else:
            rgb = (images[:, :3].float() * self.std + self.mean).clamp(0, 1)
            valid = torch.ones_like(rgb[:, :1], dtype=torch.bool)
        return self.prior(rgb, valid)

    def forward(self, images, visual_patches):
        if self.rgb_only:
            # The control uses RGB patch features with exactly the same learned projection size.
            weights = self.structure_embed.weight.flatten(1)
            visual = F.adaptive_avg_pool1d(visual_patches, weights.shape[1])
            tokens = F.linear(visual, weights, self.structure_embed.bias)
        else:
            tokens = self.structure_embed(self.structure_map(images)).flatten(2).transpose(1, 2)
        if self.permutation is not None:
            tokens = tokens.index_select(1, self.permutation)
        return tokens
