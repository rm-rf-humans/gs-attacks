from __future__ import annotations

import torch
import torch.nn.functional as F

from glasssplat.watermark.dct import block_dct, block_idct

_Y_TABLE = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
_C_TABLE = torch.full((8, 8), 99.0)
_C_TABLE[:4, :4] = torch.tensor([[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]])


def _quality_scale(q: float) -> float:
    q = min(max(q, 1), 100)
    return (5000 / q if q < 50 else 200 - 2 * q) / 100


def rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.stack([y, cb, cr], 1)


def ycbcr_to_rgb(x: torch.Tensor) -> torch.Tensor:
    y, cb, cr = x[:, 0], x[:, 1] - 0.5, x[:, 2] - 0.5
    return torch.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], 1)


def _round(x: torch.Tensor, differentiable: bool) -> torch.Tensor:
    r = torch.round(x)
    return r + (x - r) ** 3 if differentiable else r


def _codec(ch: torch.Tensor, table: torch.Tensor, differentiable: bool) -> torch.Tensor:
    c = block_dct(ch * 255 - 128)
    q = table.to(ch.device, ch.dtype)
    return (block_idct(_round(c / q, differentiable) * q) + 128) / 255


def jpeg(x: torch.Tensor, quality: float = 50, differentiable: bool = True) -> torch.Tensor:
    B, _, H, W = x.shape
    ph, pw = (-H) % 16, (-W) % 16
    xp = F.pad(x, (0, pw, 0, ph), mode="replicate")
    s = _quality_scale(quality)
    yt = (_Y_TABLE * s).round().clamp(min=1)
    ct = (_C_TABLE * s).round().clamp(min=1)
    ycc = rgb_to_ycbcr(xp)
    y = _codec(ycc[:, :1], yt, differentiable)
    chroma = F.avg_pool2d(ycc[:, 1:], 2)
    cpad_h, cpad_w = (-chroma.shape[2]) % 8, (-chroma.shape[3]) % 8
    chroma = F.pad(chroma, (0, cpad_w, 0, cpad_h), mode="replicate")
    chroma = _codec(chroma, ct, differentiable)[:, :, : xp.shape[2] // 2, : xp.shape[3] // 2]
    chroma = F.interpolate(chroma, scale_factor=2, mode="bilinear", align_corners=False)
    out = ycbcr_to_rgb(torch.cat([y, chroma], 1))
    return out[:, :, :H, :W].clamp(0, 1)
