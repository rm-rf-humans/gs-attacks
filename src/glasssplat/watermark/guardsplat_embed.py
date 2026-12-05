from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from glasssplat.data.nerf_synthetic import SceneData
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render
from glasssplat.metrics.image import ssim
from glasssplat.utils.logging import RunLogger


@dataclass
class GuardSplatEmbedConfig:
    num_epochs: int = 100
    train_cams: int = 200
    batch_size: int = 16
    learning_rate: float = 5e-3
    k_rest: float = 20.0
    lambda_msg: float = 0.03
    lambda_off: float = 10.0
    lambda_recon: float = 1.0
    lambda_dssim: float = 0.2
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "GuardSplatEmbedConfig":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


def guardsplat_embed(clean: GaussianModel, scene: SceneData, decoder, message: torch.Tensor,
                     cfg: GuardSplatEmbedConfig, device, logger: RunLogger | None = None) -> GaussianModel:
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    for p in list(lp.parameters()) + list(decoder.parameters()):
        p.requires_grad_(False)
    decoder.eval()
    rng = np.random.default_rng(cfg.seed)
    target = message.to(device)
    base = clean.clone()
    for p in base.params.values():
        p.requires_grad_(False)
    sh0, shN = base.params["sh0"].detach(), base.params["shN"].detach()
    off0 = torch.zeros_like(sh0, requires_grad=True)
    offN = torch.zeros_like(shN, requires_grad=True)
    opt = torch.optim.Adam([{"params": [off0], "lr": cfg.learning_rate},
                            {"params": [offN], "lr": cfg.learning_rate / cfg.k_rest}], lr=0.0, eps=1e-15)
    train_idx = scene.train_idx
    step = 0
    for epoch in range(1, cfg.num_epochs + 1):
        cams = [scene.cameras[train_idx[i]] for i in rng.choice(len(train_idx), cfg.train_cams,
                                                                 replace=cfg.train_cams > len(train_idx))]
        for b in range(0, len(cams), cfg.batch_size):
            batch = cams[b:b + cfg.batch_size]
            with torch.no_grad():
                gts = render(base, batch, background=scene.background, clamp="hard").image
            p_sh0, p_shN = sh0 + off0, shN + offN
            pds = _render_with_sh(base, p_sh0, p_shN, batch, scene.background)
            rgb = (1 - cfg.lambda_dssim) * (pds - gts).abs().mean() + cfg.lambda_dssim * (1 - ssim(pds, gts))
            recon = rgb + lp(pds, gts, normalize=False).sum() / len(batch)
            logits = decoder(pds)
            msg = F.binary_cross_entropy_with_logits(logits, target.expand_as(logits))
            off = off0.pow(2).mean() + offN.pow(2).mean()
            loss = cfg.lambda_recon * recon + cfg.lambda_msg * msg + cfg.lambda_off * off
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        if logger and (epoch % 10 == 0 or epoch == 1):
            with torch.no_grad():
                acc = float(((logits > 0).float() == target).float().mean())
            logger.log(step, epoch=epoch, gs_recon=float(recon), gs_msg=float(msg), gs_off=float(off), gs_bit_acc=acc)
    out = base.clone()
    out.params["sh0"].data = (sh0 + off0).detach()
    out.params["shN"].data = (shN + offN).detach()
    return out


def _render_with_sh(model: GaussianModel, sh0: torch.Tensor, shN: torch.Tensor, cams, bg) -> torch.Tensor:
    tmp = GaussianModel.__new__(GaussianModel)
    torch.nn.Module.__init__(tmp)
    tmp.sh_degree = model.sh_degree
    tmp.params = {**{k: v for k, v in model.params.items() if k not in ("sh0", "shN")}, "sh0": sh0, "shN": shN}
    return render(tmp, cams, background=bg, clamp="hard").image
