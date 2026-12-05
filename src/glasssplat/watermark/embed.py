from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from glasssplat.data.nerf_synthetic import SceneData
from glasssplat.eval.poses import jitter_cameras
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render, render_many
from glasssplat.metrics.image import image_loss
from glasssplat.utils.logging import RunLogger
from glasssplat.watermark.decoders import WatermarkDecoder
from glasssplat.watermark.distortions import DistortionConfig, DistortionLayer


@dataclass
class EmbedConfig:
    steps: int = 1000
    lr: float = 5e-3
    lr_geometry_scale: float = 0.1
    params: str = "colour"
    distortion: bool = True
    views_per_step: int = 8
    lam: float = 1.0
    delta_reg: float = 0.0
    pose_jitter_deg: float = 0.0
    pose_jitter_shift: float = 0.0
    shift_eot_px: float = 0.0
    distortions: dict | None = None
    log_every: int = 100
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "EmbedConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _optimizer(model: GaussianModel, cfg: EmbedConfig) -> torch.optim.Optimizer:
    model.set_trainable(cfg.params)
    groups = []
    for k, p in model.params.items():
        if not p.requires_grad:
            continue
        lr = cfg.lr if k in ("sh0", "shN") else cfg.lr * cfg.lr_geometry_scale
        if k == "shN":
            lr = lr / 20
        groups.append({"params": [p], "lr": lr, "name": k})
    return torch.optim.Adam(groups, eps=1e-15)


def optimise_message(model: GaussianModel, scene: SceneData, decoder: WatermarkDecoder, target: torch.Tensor,
                     cfg: EmbedConfig, device: torch.device, view_idx: list[int],
                     reference: torch.Tensor, logger: RunLogger | None = None, tag: str = "embed",
                     reference_model: GaussianModel | None = None) -> GaussianModel:
    jitter = cfg.pose_jitter_deg > 0 or cfg.pose_jitter_shift > 0
    if jitter and reference_model is None:
        raise ValueError("pose jitter needs reference_model")
    jrng = np.random.default_rng(cfg.seed + 7919)
    rng = np.random.default_rng(cfg.seed)
    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad_(False)
    distort = DistortionLayer(DistortionConfig.from_dict(cfg.distortions), seed=cfg.seed)
    distort.train(cfg.distortion)
    opt = _optimizer(model, cfg)
    target = target.to(device)
    anchors = {k: p.detach().clone() for k, p in model.params.items() if p.requires_grad} if cfg.delta_reg else {}
    for step in range(cfg.steps):
        pick = rng.choice(len(view_idx), size=cfg.views_per_step, replace=False)
        cams = [scene.cameras[view_idx[i]] for i in pick]
        if jitter:
            cams = jitter_cameras(cams, jrng, cfg.pose_jitter_deg, cfg.pose_jitter_shift, scene.extent)
            with torch.no_grad():
                ref = render(reference_model, cams, background=scene.background).image
        else:
            ref = reference[pick].to(device)
        img = render(model, cams, background=scene.background).image
        if cfg.distortion:
            dec_in = torch.cat([distort(img[i:i + 1]) for i in range(img.shape[0])])
        else:
            dec_in = img
        if cfg.shift_eot_px > 0:
            dec_in = random_translate(dec_in, cfg.shift_eot_px, jrng)
        logits = decoder(dec_in)
        bce = F.binary_cross_entropy_with_logits(logits, target.expand_as(logits))
        fid = image_loss(img, ref)
        loss = bce + cfg.lam * fid
        if anchors:
            loss = loss + cfg.delta_reg * sum((model.params[k] - a).pow(2).mean() for k, a in anchors.items())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if logger and (step % cfg.log_every == 0 or step == cfg.steps - 1):
            with torch.no_grad():
                acc = float(((logits > 0).float() == target).float().mean())
            logger.log(step, **{f"{tag}_bce": float(bce), f"{tag}_fid": float(fid), f"{tag}_bit_acc": acc})
    model.set_trainable("all")
    return model


def random_translate(x: torch.Tensor, max_px: float, rng: np.random.Generator) -> torch.Tensor:
    n, _, h, w = x.shape
    t = torch.as_tensor(rng.uniform(-max_px, max_px, (n, 2)), dtype=x.dtype, device=x.device)
    theta = torch.zeros(n, 2, 3, dtype=x.dtype, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = 2 * t[:, 0] / w
    theta[:, 1, 2] = 2 * t[:, 1] / h
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def embed_message(clean: GaussianModel, scene: SceneData, decoder: WatermarkDecoder, message: torch.Tensor,
                  cfg: EmbedConfig, device: torch.device, logger: RunLogger | None = None) -> GaussianModel:
    train_idx = scene.train_idx
    jitter = cfg.pose_jitter_deg > 0 or cfg.pose_jitter_shift > 0
    reference = None if jitter else render_many(clean, [scene.cameras[i] for i in train_idx],
                                                background=scene.background)
    marked = clean.clone()
    return optimise_message(marked, scene, decoder, message, cfg, device, train_idx, reference, logger, "embed",
                            reference_model=clean if jitter else None)
