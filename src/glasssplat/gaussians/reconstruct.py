from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from gsplat.strategy import DefaultStrategy

from glasssplat.data.nerf_synthetic import SceneData
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render, render_many
from glasssplat.metrics.image import psnr, ssim
from glasssplat.utils.logging import RunLogger


@dataclass
class ReconConfig:
    steps: int = 7000
    init_points: int = 100_000
    init_half_extent: float = 1.3
    sh_degree: int = 3
    sh_increase_every: int = 1000
    batch_size: int = 1
    ssim_lambda: float = 0.2
    lr_means: float = 1.6e-4
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacities: float = 5e-2
    lr_sh0: float = 2.5e-3
    lr_shN: float = 2.5e-3 / 20
    refine_start: int = 500
    refine_stop: int = 5000
    reset_every: int = 3000
    refine_every: int = 100
    grow_grad2d: float = 2e-4
    max_gaussians: int = 400_000
    eval_every: int = 1000
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "ReconConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _make_optimizers(model: GaussianModel, cfg: ReconConfig, scene_scale: float) -> dict[str, torch.optim.Optimizer]:
    lrs = {"means": cfg.lr_means * scene_scale, "scales": cfg.lr_scales, "quats": cfg.lr_quats,
           "opacities": cfg.lr_opacities, "sh0": cfg.lr_sh0, "shN": cfg.lr_shN}
    return {k: torch.optim.Adam([{"params": model.params[k], "lr": lr, "name": k}], eps=1e-15)
            for k, lr in lrs.items()}


def evaluate_views(model: GaussianModel, scene: SceneData, idx: list[int]) -> dict[str, float]:
    cams = [scene.cameras[i] for i in idx]
    pred = render_many(model, cams, background=scene.background)
    gt = torch.from_numpy(scene.images[idx]).permute(0, 3, 1, 2)
    return {"psnr": float(psnr(pred, gt).mean()), "ssim": float(ssim(pred, gt))}


def reconstruct(scene: SceneData, cfg: ReconConfig, device: torch.device,
                logger: RunLogger | None = None) -> GaussianModel:
    g = torch.Generator().manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = GaussianModel.random_in_box(cfg.init_points, cfg.init_half_extent, cfg.sh_degree, g, device)
    scene_scale = scene.extent * 1.1
    optim = _make_optimizers(model, cfg, scene_scale)
    strategy = DefaultStrategy(refine_start_iter=cfg.refine_start, refine_stop_iter=cfg.refine_stop,
                               reset_every=cfg.reset_every, refine_every=cfg.refine_every,
                               grow_grad2d=cfg.grow_grad2d, verbose=False)
    strategy.check_sanity(model.params, optim)
    state = strategy.initialize_state(scene_scale=scene_scale)
    sched = torch.optim.lr_scheduler.ExponentialLR(optim["means"], gamma=0.01 ** (1.0 / cfg.steps))

    train_idx = scene.train_idx
    images = torch.from_numpy(scene.images).permute(0, 3, 1, 2)
    for step in range(cfg.steps):
        idx = rng.choice(train_idx, size=cfg.batch_size, replace=False)
        cams = [scene.cameras[i] for i in idx]
        gt = images[idx].to(device)
        deg = min(step // cfg.sh_increase_every, cfg.sh_degree)
        out = render(model, cams, background=scene.background, sh_degree=deg, clamp="none")
        strategy.step_pre_backward(model.params, optim, state, step, out.info)
        l1 = (out.image - gt).abs().mean()
        loss = (1 - cfg.ssim_lambda) * l1 + cfg.ssim_lambda * (1 - ssim(out.image, gt))
        loss.backward()
        for o in optim.values():
            o.step(); o.zero_grad(set_to_none=True)
        sched.step()
        if len(model) < cfg.max_gaussians:
            strategy.step_post_backward(model.params, optim, state, step, out.info, packed=False)
        if logger and (step % 200 == 0 or step == cfg.steps - 1):
            logger.log(step, loss=float(loss), n_gaussians=len(model))
        if logger and cfg.eval_every and (step + 1) % cfg.eval_every == 0:
            logger.log(step, **{f"heldout_{k}": v for k, v in evaluate_views(model, scene, scene.heldout_idx[:10]).items()})
    return model
