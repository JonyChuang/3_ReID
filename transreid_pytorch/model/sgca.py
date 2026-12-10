"""Channel-wise structure-guided adapters for the original TransReID ViT."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SGCAAdapter(nn.Module):
    def __init__(self, embed_dim, structure_dim, cfg):
        super().__init__()
        dim, heads = cfg.ADAPTER_DIM, cfg.NUM_HEADS
        if heads < 1 or dim < heads or dim % heads:
            raise ValueError('SGCA.ADAPTER_DIM must be divisible by SGCA.NUM_HEADS.')
        self.heads, self.head_dim = heads, dim // heads
        self.channel_attention = cfg.ATTENTION_TYPE == 'channel'
        self.norm_rgb = nn.LayerNorm(embed_dim)
        self.norm_structure = nn.LayerNorm(structure_dim)
        self.q_proj = nn.Linear(embed_dim, dim)
        self.kv_proj = nn.Linear(structure_dim, 2 * dim)
        self.q_dwconv = (nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
                         if cfg.USE_DWCONV else nn.Identity())
        self.kv_dwconv = (nn.Conv2d(2 * dim, 2 * dim, 3, padding=1, groups=2 * dim)
                          if cfg.USE_DWCONV else nn.Identity())
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.out_proj = nn.Linear(dim, embed_dim)
        if cfg.ZERO_INIT_OUT:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        self.collect = False
        self.capture = False
        self.stats = {}

    def forward(self, patches, structure, grid):
        batch, count, _ = patches.shape
        if grid[0] * grid[1] != count or structure.shape[:2] != (batch, count):
            raise ValueError('RGB patches and structure tokens must share their patch grid.')
        q = self.q_proj(self.norm_rgb(patches)).transpose(1, 2).reshape(batch, -1, *grid)
        kv = self.kv_proj(self.norm_structure(structure)).transpose(1, 2).reshape(batch, -1, *grid)
        q = self.q_dwconv(q).reshape(batch, self.heads, self.head_dim, count)
        k, v = (item.reshape(batch, self.heads, self.head_dim, count)
                for item in self.kv_dwconv(kv).chunk(2, dim=1))
        if not self.channel_attention:
            q, k, v = (item.transpose(-2, -1) for item in (q, k, v))
        q, k = F.normalize(q, dim=-1, eps=1e-6), F.normalize(k, dim=-1, eps=1e-6)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        out = attn @ v
        if not self.channel_attention:
            out = out.transpose(-2, -1)
        out = out.reshape(batch, -1, count).transpose(1, 2)
        delta = self.out_proj(out)
        result = patches + delta
        if self.collect or self.capture:
            with torch.no_grad():
                residual = delta.float().norm(dim=-1)
                before = patches.float().norm(dim=-1)
                probabilities = attn.float()
                self.stats = {
                    'ratio': residual.mean() / (before.mean() + 1e-8),
                    'entropy': -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1).mean()
                    / math.log(max(attn.shape[-1], 2)),
                    'attention_shape': tuple(attn.shape),
                }
                if self.capture:
                    self.stats.update(before=before.cpu(), after=result.float().norm(dim=-1).cpu(),
                                      residual=residual.cpu())
        return result


def install_sgca(backbone, cfg):
    from .sgca_structure import StructureEncoder

    options = cfg.SGCA
    if (options.STRUCTURE_TYPE != 'ciconv_w' or options.KV_SOURCE not in ('rgb', 'structure')
            or options.ATTENTION_TYPE not in ('channel', 'spatial')
            or options.INSERT_POSITION not in ('pre_mhsa', 'post_mhsa')):
        raise ValueError('Unsupported SGCA structure, source, attention type or insertion position.')
    layers = options.LAYERS
    if not layers or len(set(layers)) != len(layers) or not all(1 <= i <= len(backbone.blocks) for i in layers):
        raise ValueError('SGCA.LAYERS must contain unique one-based backbone layer numbers.')
    if backbone.local_feature or backbone.gem_pool:
        raise ValueError('SGCA uses the global CLS ViT path.')
    backbone.sgca_encoder = StructureEncoder(backbone.patch_embed, cfg)
    for layer in layers:
        block = backbone.blocks[layer - 1]
        block.sgca = SGCAAdapter(backbone.embed_dim, options.STRUCTURE_DIM, options)
        block.sgca_position = options.INSERT_POSITION
