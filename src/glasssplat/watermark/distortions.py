from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from glasssplat.watermark.jpeg import jpeg


def gaussian_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    return (x + sigma * torch.randn_like(x)).clamp(0, 1)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = max(3, int(2 * math.ceil(2 * sigma) + 1))
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-t**2 / (2 * sigma**2)); g = g / g.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).expand(C, 1, 1, k), groups=C)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).expand(C, 1, k, 1), groups=C)
    return x


def colour_jitter(x: torch.Tensor, brightness: float, contrast: float, saturation: float) -> torch.Tensor:
    x = x * (1 + brightness)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (1 + contrast) + mean
    grey = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:])
    x = (x - grey) * (1 + saturation) + grey
    return x.clamp(0, 1)


def rotate(x: torch.Tensor, degrees: float) -> torch.Tensor:
    a = math.radians(degrees)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0]],
                         dtype=x.dtype, device=x.device).expand(x.shape[0], 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def brightness(x: torch.Tensor, delta: float) -> torch.Tensor:
    return (x + delta).clamp(0, 1)


def crop_resize(x: torch.Tensor, area: float, rng: random.Random | None = None) -> torch.Tensor:
    rng = rng or random
    _, _, H, W = x.shape
    s = math.sqrt(area)
    h, w = max(8, int(H * s)), max(8, int(W * s))
    y0, x0 = rng.randint(0, H - h), rng.randint(0, W - w)
    return F.interpolate(x[:, :, y0:y0 + h, x0:x0 + w], size=(H, W), mode="bilinear", align_corners=False)


def center_crop_resize(x: torch.Tensor, area: float) -> torch.Tensor:
    _, _, H, W = x.shape
    s = math.sqrt(area)
    h, w = int(H * s), int(W * s)
    y0, x0 = (H - h) // 2, (W - w) // 2
    return F.interpolate(x[:, :, y0:y0 + h, x0:x0 + w], size=(H, W), mode="bilinear", align_corners=False)


def down_up(x: torch.Tensor, factor: float) -> torch.Tensor:
    _, _, H, W = x.shape
    small = F.interpolate(x, scale_factor=factor, mode="bilinear", antialias=True, align_corners=False)
    return F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False)


@dataclass
class DistortionConfig:
    enabled: bool = True
    p_identity: float = 0.2
    noise_sigma: tuple[float, float] = (0.0, 0.04)
    blur_sigma: tuple[float, float] = (0.4, 1.5)
    jitter: float = 0.2
    crop_area: tuple[float, float] = (0.4, 1.0)
    resize: tuple[float, float] = (0.4, 1.0)
    jpeg_quality: tuple[float, float] = (40, 90)
    rotate_deg: float = 15.0
    ops: list[str] = field(default_factory=lambda: ["noise", "blur", "jitter", "crop", "resize", "jpeg", "rotate"])

    @classmethod
    def from_dict(cls, d: dict | None) -> "DistortionConfig":
        d = d or {}
        return cls(**{k: (tuple(v) if isinstance(v, list) and k != "ops" else v)
                      for k, v in d.items() if k in cls.__dataclass_fields__})


class DistortionLayer(torch.nn.Module):
    def __init__(self, cfg: DistortionConfig | None = None, seed: int = 0):
        super().__init__()
        self.cfg = cfg or DistortionConfig()
        self.rng = random.Random(seed)
        self.strength = 1.0

    def _u(self, lo: float, hi: float, identity: float) -> float:
        v = self.rng.uniform(lo, hi)
        return identity + self.strength * (v - identity)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, r = self.cfg, self.rng
        if not c.enabled or not self.training or r.random() < c.p_identity:
            return x
        op = r.choice(c.ops)
        if op == "noise":
            return gaussian_noise(x, self._u(*c.noise_sigma, 0.0))
        if op == "blur":
            sigma = self._u(*c.blur_sigma, 0.0)
            return gaussian_blur(x, sigma) if sigma > 0.05 else x
        if op == "jitter":
            j = c.jitter * self.strength
            return colour_jitter(x, r.uniform(-j, j), r.uniform(-j, j), r.uniform(-j, j))
        if op == "crop":
            return crop_resize(x, self._u(*c.crop_area, 1.0), r)
        if op == "resize":
            return down_up(x, self._u(*c.resize, 1.0))
        if op == "jpeg":
            return jpeg(x, self._u(*c.jpeg_quality, 100.0), differentiable=True)
        if op == "rotate":
            return rotate(x, self.strength * r.uniform(-c.rotate_deg, c.rotate_deg))
        raise ValueError(op)
