from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from glasssplat.data.cameras import Camera
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render
from glasssplat.metrics.bits import bit_accuracy, bit_log_loss, matching_bits
from glasssplat.metrics.detection import pooled_scores, tpr_at_threshold
from glasssplat.watermark.decoders import WatermarkDecoder

POOL_SIZES = (1, 4, 16)


@torch.no_grad()
def decode_cameras(model: GaussianModel, cameras: list[Camera], decoder: WatermarkDecoder, device,
                   background=(1.0, 1.0, 1.0), edit: Callable | None = None, batch: int = 16,
                   return_images: bool = False):
    probs, imgs = [], []
    for i in range(0, len(cameras), batch):
        x = render(model, cameras[i:i + batch], background=background, clamp="hard").image
        if edit is not None:
            x = edit(x)
        probs.append(decoder.probs(x).cpu())
        if return_images:
            imgs.append(x.cpu())
    probs = torch.cat(probs)
    return (probs, torch.cat(imgs)) if return_images else probs


def summarise(probs: torch.Tensor, message: torch.Tensor, taus: dict[int, int], seed: int = 0,
              pool_groups: int = 200) -> dict[str, float]:
    out = {"bce": bit_log_loss(probs, message), "bit_acc": bit_accuracy(probs, message)}
    g = torch.Generator().manual_seed(seed)
    for n in POOL_SIZES:
        if n > probs.shape[0]:
            continue
        s = pooled_scores(probs, message, n, g, num_groups=None if n == 1 else pool_groups)
        out[f"tpr@n{n}"] = tpr_at_threshold(s, taus[n])
    out["mean_match"] = float(matching_bits(probs, message).float().mean())
    return out


def null_scores(null_probs: torch.Tensor, n: int, num_messages: int = 200, seed: int = 0,
                pool_groups: int = 200) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(num_messages):
        m = torch.randint(0, 2, (null_probs.shape[1],), generator=g).float()
        out.append(pooled_scores(null_probs, m, n, g, num_groups=None if n == 1 else pool_groups).numpy())
    return np.concatenate(out)
