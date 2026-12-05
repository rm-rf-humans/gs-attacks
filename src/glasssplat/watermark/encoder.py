from __future__ import annotations

import torch
from torch import nn

from glasssplat.watermark.decoders.cnn import conv_bn_relu


class HiDDeNEncoder(nn.Module):
    def __init__(self, bits: int = 32, channels: int = 32, blocks: int = 4, strength: float = 0.05):
        super().__init__()
        self.strength = strength
        self.features = nn.Sequential(conv_bn_relu(3, channels),
                                      *[conv_bn_relu(channels, channels) for _ in range(blocks - 1)])
        self.mix = conv_bn_relu(channels + bits + 3, channels)
        self.out = nn.Conv2d(channels, 3, 1)

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        xn = x * 2 - 1
        m = (message * 2 - 1)[:, :, None, None].expand(B, -1, H, W)
        h = self.mix(torch.cat([self.features(xn), m, xn], 1))
        residual = torch.tanh(self.out(h))
        return (x + self.strength * residual).clamp(0, 1)


class PatternEncoder(nn.Module):
    def __init__(self, bits: int = 32, size: int = 128, channels: int = 16, strength: float = 0.05):
        super().__init__()
        self.strength = strength
        self.patterns = nn.Parameter(torch.randn(bits, 3, size, size) * 0.1)
        self.mask_net = nn.Sequential(conv_bn_relu(3, channels), conv_bn_relu(channels, channels),
                                      nn.Conv2d(channels, 1, 3, 1, 1))
        nn.init.zeros_(self.mask_net[-1].weight)
        nn.init.constant_(self.mask_net[-1].bias, 3.0)

    def carrier(self, message: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        r = torch.einsum("bl,lchw->bchw", message * 2 - 1, self.patterns)
        if r.shape[-2:] != size:
            r = nn.functional.interpolate(r, size=size, mode="bilinear", align_corners=False)
        return torch.tanh(r)

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        mask = torch.sigmoid(self.mask_net(x * 2 - 1))
        return (x + self.strength * mask * self.carrier(message, x.shape[-2:])).clamp(0, 1)
