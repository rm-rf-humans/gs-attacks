from __future__ import annotations

from typing import Callable

import torch

from glasssplat.gaussians.model import GaussianModel

SceneEdit = Callable[[GaussianModel], GaussianModel]


def prune_random(frac: float, seed: int = 0) -> SceneEdit:
    def f(m: GaussianModel) -> GaussianModel:
        g = torch.Generator().manual_seed(seed)
        keep = torch.rand(len(m), generator=g) >= frac
        return m.subset(keep.to(m.device))
    return f


def prune_low_opacity(frac: float) -> SceneEdit:
    def f(m: GaussianModel) -> GaussianModel:
        op = m.params["opacities"].detach()
        thr = torch.quantile(op.float().cpu(), frac).to(op.device)
        return m.subset(op > thr)
    return f


def param_noise(sigma_means: float, sigma_colour: float, seed: int = 0) -> SceneEdit:
    def f(m: GaussianModel) -> GaussianModel:
        out = m.clone()
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for k, s in (("means", sigma_means), ("sh0", sigma_colour)):
                p = out.params[k]
                p.add_(s * torch.randn(p.shape, generator=g).to(p.device))
        return out
    return f


def drop_view_dependent(m: GaussianModel) -> GaussianModel:
    out = m.clone()
    with torch.no_grad():
        out.params["shN"].zero_()
    return out


SCENE_EDITS: dict[str, SceneEdit] = {
    "prune_rand25": prune_random(0.25),
    "prune_rand50": prune_random(0.50),
    "prune_lowopa25": prune_low_opacity(0.25),
    "param_noise": param_noise(0.002, 0.05),
    "drop_sh_rest": drop_view_dependent,
}
