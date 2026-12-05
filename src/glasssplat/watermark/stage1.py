from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from glasssplat.data.photos import CropDataset, GPUCropSampler, scene_image_paths
from glasssplat.metrics.bits import bit_accuracy, bit_log_loss
from glasssplat.metrics.image import image_loss, psnr
from glasssplat.utils.logging import RunLogger
from glasssplat.watermark.decoders import WatermarkDecoder, build_decoder
from glasssplat.watermark.decoders.spread_spectrum import SpreadSpectrumDecoder, SpreadSpectrumEmbedder
from glasssplat.watermark.distortions import DistortionConfig, DistortionLayer
from glasssplat.watermark.encoder import HiDDeNEncoder, PatternEncoder
from glasssplat.watermark.messages import random_messages


@dataclass
class Stage1Config:
    decoder: str = "cnn"
    decoder_kwargs: dict = field(default_factory=dict)
    encoder: str = "pattern"
    bits: int = 32
    crop: int = 128
    steps: int = 6000
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.0
    w_img: float = 0.7
    w_img_start: int = 1000
    w_img_ramp: int = 1000
    strength_start: float = 0.3
    strength_end: float = 0.05
    strength_anneal: tuple[int, int] = (1000, 3000)
    distortion_start: int = 300
    distortion_ramp: int = 1500
    ss_alpha: float = 0.02
    distortions: dict = field(default_factory=dict)
    eval_every: int = 500
    num_workers: int = 0
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "Stage1Config":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def build_encoder(cfg: Stage1Config, decoder: WatermarkDecoder) -> torch.nn.Module:
    if isinstance(decoder, SpreadSpectrumDecoder):
        return SpreadSpectrumEmbedder(decoder, cfg.ss_alpha)
    if cfg.encoder == "hidden":
        return HiDDeNEncoder(cfg.bits, strength=cfg.strength_start)
    return PatternEncoder(cfg.bits, cfg.crop, strength=cfg.strength_start)


def ramp(step: int, start: int, length: int) -> float:
    return float(min(1.0, max(0.0, (step - start) / max(1, length))))


@torch.no_grad()
def evaluate_pair(encoder, decoder, images: torch.Tensor, device, seed: int = 123,
                  distort=None) -> dict[str, float]:
    encoder.eval(); decoder.eval()
    g = torch.Generator().manual_seed(seed)
    msgs = random_messages(images.shape[0], decoder.bits, generator=g)
    out = {}
    probs, ps, null_probs = [], [], []
    for i in range(0, images.shape[0], 64):
        x = images[i:i + 64].to(device); m = msgs[i:i + 64].to(device)
        xw = encoder(x, m)
        if distort is not None:
            xw = distort(xw)
        probs.append(decoder.probs(xw).cpu()); ps.append(psnr(xw, x).cpu())
        null_probs.append(decoder.probs(x).cpu())
    probs, ps, null_probs = torch.cat(probs), torch.cat(ps), torch.cat(null_probs)
    out["bce"] = bit_log_loss(probs, msgs)
    out["bit_acc"] = bit_accuracy(probs, msgs)
    out["psnr"] = float(ps.mean())
    out["null_bit_acc"] = bit_accuracy(null_probs, msgs)
    return out


def train_stage1(cfg: Stage1Config, data_root: Path, scenes: list[str], device: torch.device,
                 logger: RunLogger, val_scenes: list[str] | None = None) -> tuple[torch.nn.Module, WatermarkDecoder]:
    torch.manual_seed(cfg.seed)
    decoder = build_decoder(cfg.decoder, bits=cfg.bits, input_size=cfg.crop, **cfg.decoder_kwargs).to(device)
    encoder = build_encoder(cfg, decoder).to(device)
    paths = [p for s in scenes for p in scene_image_paths(data_root, s)]
    if device.type == "cuda":   # crops cut on the GPU; the CPU path starves an H100
        sampler = GPUCropSampler(paths, device, crop=cfg.crop, seed=cfg.seed)
        batches = (sampler.sample(cfg.batch_size) for _ in range(cfg.steps))
    else:
        ds = CropDataset(paths, crop=cfg.crop, length=cfg.steps * cfg.batch_size, seed=cfg.seed)
        batches = iter(DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, drop_last=True))
    val_paths = [p for s in (val_scenes or []) for p in scene_image_paths(data_root, s)[::4]]
    val_ds = (CropDataset(val_paths, crop=cfg.crop, length=256, seed=999) if val_paths
              else CropDataset(paths, crop=cfg.crop, length=256, seed=999))
    val_images = torch.stack([val_ds[i] for i in range(256)])

    distort = DistortionLayer(DistortionConfig.from_dict(cfg.distortions), seed=cfg.seed).to(device)
    params = list(decoder.parameters()) + [p for p in encoder.parameters() if p.requires_grad
                                           and not any(p is q for q in decoder.parameters())]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.05)
    g = torch.Generator().manual_seed(cfg.seed)
    learn_encoder = not isinstance(encoder, SpreadSpectrumEmbedder)

    for step, x in enumerate(itertools.islice(batches, cfg.steps)):
        encoder.train(); decoder.train(); distort.train()
        if learn_encoder:
            a0, a1 = cfg.strength_anneal
            encoder.strength = cfg.strength_start + (cfg.strength_end - cfg.strength_start) * ramp(step, a0, a1 - a0)
        x = x.to(device)
        m = random_messages(x.shape[0], cfg.bits, device, g)
        xw = encoder(x, m)
        distort.strength = ramp(step, cfg.distortion_start, cfg.distortion_ramp)
        logits = decoder(distort(xw) if distort.strength > 0 else xw)
        bce = F.binary_cross_entropy_with_logits(logits, m)
        w_img = cfg.w_img * ramp(step, cfg.w_img_start, cfg.w_img_ramp) if learn_encoder else 0.0
        img = image_loss(xw, x) if learn_encoder else torch.zeros((), device=device)
        loss = bce + w_img * img
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 100 == 0:
            with torch.no_grad():
                acc = float(((logits > 0) == (m > 0.5)).float().mean())
            logger.log(step, loss=float(loss), bce=float(bce), img=float(img), train_bit_acc=acc,
                       strength=float(getattr(encoder, "strength", 0.0)), distortion=distort.strength, w_img=w_img)
        if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
            ev = evaluate_pair(encoder, decoder, val_images, device)
            logger.log(step, **{f"val_{k}": v for k, v in ev.items()})
    return encoder, decoder


def save_decoder(decoder: WatermarkDecoder, cfg: Stage1Config, path: Path) -> None:
    write_decoder(decoder, cfg.decoder, {"bits": cfg.bits, "input_size": cfg.crop, **cfg.decoder_kwargs}, path)


def write_decoder(decoder: WatermarkDecoder, name: str, kwargs: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = decoder.learned_state_dict() if hasattr(decoder, "learned_state_dict") else decoder.state_dict()
    torch.save({"name": name, "kwargs": kwargs, "state_dict": sd}, path)


def load_decoder(path: str | Path, device="cpu") -> WatermarkDecoder:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    dec = build_decoder(ckpt["name"], **ckpt["kwargs"])
    partial = hasattr(dec, "learned_state_dict")
    missing, unexpected = dec.load_state_dict(ckpt["state_dict"], strict=not partial)
    if partial and (unexpected or any(k.startswith(dec.learned_prefix) for k in missing)):
        raise RuntimeError(f"{path}: learned weights do not match ({missing=}, {unexpected=})")
    return dec.to(device).eval()
