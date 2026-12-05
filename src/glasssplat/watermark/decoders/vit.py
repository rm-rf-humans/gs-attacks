from __future__ import annotations

import math

import torch
from torch import nn

from glasssplat.watermark.decoders.base import WatermarkDecoder


def sincos_2d(h: int, w: int, dim: int) -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4 - 1)))
    y = y.flatten()[:, None] * omega[None]
    x = x.flatten()[:, None] * omega[None]
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], 1)[None]


def conv_stem(width: int) -> nn.Sequential:
    chans = [3, width // 4, width // 2, width]
    layers = []
    for cin, cout in zip(chans[:-1], chans[1:]):
        layers += [nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    layers.append(nn.Conv2d(width, width, 1))
    return nn.Sequential(*layers)


class ViTDecoder(WatermarkDecoder):
    name = "vit"

    def __init__(self, bits: int = 32, input_size: int = 128, patch: int = 8, width: int = 192,
                 depth: int = 6, heads: int = 3, mlp_ratio: float = 4.0, dropout: float = 0.0,
                 conv_stem: bool = False, pool: str = "cls", pos: str = "learned"):
        super().__init__(bits, input_size)
        self.pool = pool
        if conv_stem:
            self.patch_embed = globals()["conv_stem"](width)
            grid = input_size // 8
        else:
            self.patch_embed = nn.Conv2d(3, width, patch, patch)
            grid = input_size // patch
        n_extra = 1 if pool == "cls" else 0
        self.cls = nn.Parameter(torch.zeros(1, 1, width)) if pool == "cls" else None
        if pos == "sincos":
            pe = sincos_2d(grid, grid, width)
            if n_extra:
                pe = torch.cat([torch.zeros(1, 1, width), pe], 1)
            self.register_buffer("pos", pe)
        else:
            self.pos = nn.Parameter(torch.randn(1, grid * grid + n_extra, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, int(width * mlp_ratio), dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, bits)

    def _logits(self, x):
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        if self.cls is not None:
            t = torch.cat([self.cls.expand(t.shape[0], -1, -1), t], 1)
        t = self.norm(self.blocks(t + self.pos))
        return self.head(t[:, 0] if self.cls is not None else t.mean(1))
