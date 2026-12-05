from __future__ import annotations

import math

import torch


def dct_matrix(n: int = 8, device=None, dtype=torch.float32) -> torch.Tensor:
    k = torch.arange(n, dtype=dtype, device=device)
    D = torch.cos(math.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    D[0] /= math.sqrt(2)
    return D * math.sqrt(2 / n)


def to_blocks(x: torch.Tensor, n: int = 8) -> torch.Tensor:
    B, C, H, W = x.shape
    return x.view(B, C, H // n, n, W // n, n).permute(0, 1, 2, 4, 3, 5)


def from_blocks(b: torch.Tensor) -> torch.Tensor:
    B, C, h, w, n, _ = b.shape
    return b.permute(0, 1, 2, 4, 3, 5).reshape(B, C, h * n, w * n)


def block_dct(x: torch.Tensor, n: int = 8) -> torch.Tensor:
    D = dct_matrix(n, x.device, x.dtype)
    return D @ to_blocks(x, n) @ D.T


def block_idct(c: torch.Tensor) -> torch.Tensor:
    D = dct_matrix(c.shape[-1], c.device, c.dtype)
    return from_blocks(D.T @ c @ D)
