from __future__ import annotations

from dataclasses import dataclass

import torch

from glasssplat.data.nerf_synthetic import SceneData
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render_many
from glasssplat.utils.logging import RunLogger
from glasssplat.watermark.decoders import WatermarkDecoder
from glasssplat.watermark.embed import EmbedConfig, optimise_message


@dataclass
class WhiteBoxConfig:
    steps: int = 1000
    lr: float = 5e-3
    params: str = "colour"
    views_per_step: int = 8
    lam_a: float = 1.0
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "WhiteBoxConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@torch.no_grad()
def read_message(model: GaussianModel, scene: SceneData, decoder: WatermarkDecoder, device) -> torch.Tensor:
    cams = [scene.cameras[i] for i in scene.train_idx]
    imgs = render_many(model, cams, background=scene.background)
    probs = torch.cat([decoder.probs(imgs[i:i + 32].to(device)).cpu() for i in range(0, len(imgs), 32)])
    return ((probs > 0.5).float().mean(0) > 0.5).float()


def whitebox_attack(marked: GaussianModel, scene: SceneData, decoder: WatermarkDecoder, cfg: WhiteBoxConfig,
                    device, logger: RunLogger | None = None) -> tuple[GaussianModel, dict]:
    m_hat = read_message(marked, scene, decoder, device)
    g = torch.Generator().manual_seed(50_000 + cfg.seed)
    flip = torch.randperm(m_hat.numel(), generator=g)[: m_hat.numel() // 2]
    m_prime = m_hat.clone()
    m_prime[flip] = 1 - m_prime[flip]
    train_idx = scene.train_idx
    reference = render_many(marked, [scene.cameras[i] for i in train_idx], background=scene.background)
    ecfg = EmbedConfig(steps=cfg.steps, lr=cfg.lr, params=cfg.params, distortion=False,
                       views_per_step=cfg.views_per_step, lam=cfg.lam_a, seed=cfg.seed, log_every=100)
    attacked = optimise_message(marked.clone(), scene, decoder, m_prime, ecfg, device, train_idx, reference,
                                logger, tag=f"attack_lam{cfg.lam_a:g}")
    return attacked, {"m_hat": m_hat, "m_prime": m_prime}
