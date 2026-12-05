from __future__ import annotations

from dataclasses import dataclass

import torch
from gsplat import rasterization

from glasssplat.data.cameras import Camera, stack_cameras
from glasssplat.gaussians.model import GaussianModel


def _clamp(img: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return img
    if mode == "hard":
        return img.clamp(0, 1)
    if mode == "ste":
        return img + (img.clamp(0, 1) - img).detach()
    raise ValueError(mode)


@dataclass
class RenderOutput:
    image: torch.Tensor
    alpha: torch.Tensor
    info: dict


def render(model: GaussianModel, cameras: list[Camera], background=(1.0, 1.0, 1.0),
           sh_degree: int | None = None, absgrad: bool = False, clamp: str = "ste") -> RenderOutput:
    W, H = cameras[0].width, cameras[0].height
    assert all(c.width == W and c.height == H for c in cameras), "cameras must share a resolution"
    viewmats, Ks = stack_cameras(cameras, model.device)
    p = model.activated()
    deg = model.sh_degree if sh_degree is None else sh_degree
    rgb, alpha, info = rasterization(p["means"], p["quats"], p["scales"], p["opacities"], p["colors"],
                                     viewmats, Ks, W, H, sh_degree=deg, packed=False, absgrad=absgrad)
    bg = torch.as_tensor(background, dtype=rgb.dtype, device=rgb.device)
    img = rgb + (1 - alpha) * bg
    return RenderOutput(_clamp(img.permute(0, 3, 1, 2), clamp), alpha.permute(0, 3, 1, 2), info)


@torch.no_grad()
def render_many(model: GaussianModel, cameras: list[Camera], batch: int = 8, **kw) -> torch.Tensor:
    kw.setdefault("clamp", "hard")
    out = [render(model, cameras[i:i + batch], **kw).image.cpu() for i in range(0, len(cameras), batch)]
    return torch.cat(out)
