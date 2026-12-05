from __future__ import annotations

import torch
from torch import nn

from glasssplat.watermark.dct import block_dct, block_idct
from glasssplat.watermark.decoders.base import WatermarkDecoder


def mid_frequency_mask(n: int = 8, low: int = 3, high: int = 6) -> torch.Tensor:
    u = torch.arange(n)
    s = u[:, None] + u[None, :]
    return (s >= low) & (s <= high)


def luminance(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:]


class SpreadSpectrumDecoder(WatermarkDecoder):
    name = "spread_spectrum"

    def __init__(self, bits: int = 32, input_size: int = 128, key: int = 2210, low: int = 3, high: int = 6):
        super().__init__(bits, input_size)
        mask = mid_frequency_mask(8, low, high)
        nb = input_size // 8
        g = torch.Generator().manual_seed(key)
        patterns = torch.randint(0, 2, (bits, nb, nb, int(mask.sum())), generator=g).float() * 2 - 1
        self.register_buffer("mask", mask)
        self.register_buffer("patterns", patterns)
        self.linear = nn.Linear(bits, bits)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(bits) * 10.0)
            self.linear.bias.zero_()

    def mid_coefficients(self, x: torch.Tensor) -> torch.Tensor:
        c = block_dct(luminance((x + 1) / 2))[:, 0]
        return c[..., self.mask]

    def features(self, x: torch.Tensor) -> torch.Tensor:
        c = self.mid_coefficients(x).flatten(1)
        P = self.patterns.flatten(1)
        return (c @ P.T) / (c.norm(dim=1, keepdim=True) + 1e-6)

    def _logits(self, x):
        return self.linear(self.features(x))

    def pattern_image(self, message: torch.Tensor) -> torch.Tensor:
        signs = message * 2 - 1
        coeff = torch.einsum("bl,lijm->bijm", signs, self.patterns)
        full = torch.zeros(*coeff.shape[:3], 8, 8, device=coeff.device, dtype=coeff.dtype)
        full[..., self.mask] = coeff
        res = block_idct(full[:, None])
        return res / res.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()


class SpreadSpectrumEmbedder(nn.Module):
    def __init__(self, decoder: SpreadSpectrumDecoder, alpha: float = 0.02):
        super().__init__()
        self.decoder, self.alpha = decoder, alpha

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        S = self.decoder.input_size
        res = self.decoder.pattern_image(message)
        if x.shape[-1] != S:
            res = nn.functional.interpolate(res, size=x.shape[-2:], mode="nearest")
        return (x + self.alpha * res).clamp(0, 1)
