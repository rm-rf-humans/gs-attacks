from __future__ import annotations

from typing import Callable

import torch

from glasssplat.watermark.distortions import brightness, center_crop_resize, down_up, gaussian_blur
from glasssplat.watermark.jpeg import jpeg

ImageEdit = Callable[[torch.Tensor], torch.Tensor]


def _noise(sigma: float) -> ImageEdit:
    def f(x):
        g = torch.Generator(device="cpu").manual_seed(0)
        return (x + sigma * torch.randn(x.shape, generator=g).to(x.device)).clamp(0, 1)
    return f


IMAGE_EDITS: dict[str, ImageEdit] = {
    "jpeg50": lambda x: jpeg(x, 50, differentiable=False),
    "noise0.05": _noise(0.05),
    "blur1.0": lambda x: gaussian_blur(x, 1.0),
    "crop50": lambda x: center_crop_resize(x, 0.5),
    "resize0.5": lambda x: down_up(x, 0.5),
    "brightness+0.2": lambda x: brightness(x, 0.2),
}
