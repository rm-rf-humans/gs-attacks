from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from glasssplat.gaussians.sh import num_sh_bases, rgb_to_sh0

PARAM_GROUPS = {
    "colour": ("sh0", "shN"),
    "colour_dc": ("sh0",),
    "geometry": ("means", "scales", "quats", "opacities"),
    "all": ("means", "scales", "quats", "opacities", "sh0", "shN"),
}


class GaussianModel(nn.Module):
    def __init__(self, params: dict[str, torch.Tensor], sh_degree: int = 3):
        super().__init__()
        self.params = nn.ParameterDict({k: nn.Parameter(v) for k, v in params.items()})
        self.sh_degree = sh_degree

    @classmethod
    def random_in_box(cls, n: int, half_extent: float, sh_degree: int = 3,
                      generator: torch.Generator | None = None, device="cpu") -> "GaussianModel":
        means = (torch.rand(n, 3, generator=generator) * 2 - 1) * half_extent
        rgb = torch.rand(n, 3, generator=generator)
        spacing = (2 * half_extent) / n ** (1 / 3)
        return cls.from_points(means, rgb, spacing, sh_degree, device)

    @classmethod
    def from_points(cls, points: torch.Tensor, rgb: torch.Tensor, init_scale: float,
                    sh_degree: int = 3, device="cpu", init_opacity: float = 0.1) -> "GaussianModel":
        n = points.shape[0]
        K = num_sh_bases(sh_degree)
        params = {
            "means": points.float(),
            "scales": torch.full((n, 3), math.log(init_scale)),
            "quats": torch.cat([torch.ones(n, 1), torch.zeros(n, 3)], 1),
            "opacities": torch.full((n,), math.log(init_opacity / (1 - init_opacity))),
            "sh0": rgb_to_sh0(rgb.float())[:, None, :],
            "shN": torch.zeros(n, K - 1, 3),
        }
        return cls({k: v.to(device) for k, v in params.items()}, sh_degree)

    def __len__(self) -> int:
        return self.params["means"].shape[0]

    @property
    def device(self) -> torch.device:
        return self.params["means"].device

    def activated(self) -> dict[str, torch.Tensor]:
        p = self.params
        return {
            "means": p["means"],
            "quats": p["quats"],             # gsplat normalises quaternions internally
            "scales": torch.exp(p["scales"]),
            "opacities": torch.sigmoid(p["opacities"]),
            "colors": torch.cat([p["sh0"], p["shN"]], 1),
        }

    def parameters_of(self, group: str) -> list[nn.Parameter]:
        return [self.params[k] for k in PARAM_GROUPS[group]]

    def set_trainable(self, group: str) -> None:
        keep = set(PARAM_GROUPS[group])
        for k, v in self.params.items():
            v.requires_grad_(k in keep)

    def clone(self) -> "GaussianModel":
        return GaussianModel({k: v.detach().clone() for k, v in self.params.items()}, self.sh_degree)

    def subset(self, mask: torch.Tensor) -> "GaussianModel":
        return GaussianModel({k: v.detach()[mask].clone() for k, v in self.params.items()}, self.sh_degree)

    def num_floats_per_gaussian(self) -> int:
        return sum(v[0].numel() for v in self.params.values())

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"sh_degree": self.sh_degree,
                    "params": {k: v.detach().cpu() for k, v in self.params.items()}}, path)

    @classmethod
    def load(cls, path: str | Path, device="cpu") -> "GaussianModel":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        return cls({k: v.to(device) for k, v in ckpt["params"].items()}, ckpt["sh_degree"])
