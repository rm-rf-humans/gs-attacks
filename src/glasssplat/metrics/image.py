from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(a: torch.Tensor, b: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    if a.dim() == 3:
        a, b = a[None], b[None]
    mse = (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-12)
    return 10 * torch.log10(max_val**2 / mse)


def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    x = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]
    return w.expand(channels, 1, size, size).contiguous()


def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 11, sigma: float = 1.5,
         reduce: bool = True) -> torch.Tensor:
    if a.dim() == 3:
        a, b = a[None], b[None]
    C = a.shape[1]
    w = _gaussian_window(window, sigma, C, a.device, a.dtype)
    pad = window // 2
    mu_a = F.conv2d(a, w, padding=pad, groups=C)
    mu_b = F.conv2d(b, w, padding=pad, groups=C)
    s_aa = F.conv2d(a * a, w, padding=pad, groups=C) - mu_a**2
    s_bb = F.conv2d(b * b, w, padding=pad, groups=C) - mu_b**2
    s_ab = F.conv2d(a * b, w, padding=pad, groups=C) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (s_aa + s_bb + c2))
    return m.mean() if reduce else m.flatten(1).mean(1)


def image_loss(a: torch.Tensor, b: torch.Tensor, ssim_weight: float = 1.0) -> torch.Tensor:
    return (a - b).abs().mean() + ssim_weight * (1 - ssim(a, b))
