from __future__ import annotations

import torch

EPS = 1e-6


def bit_log_loss(probs: torch.Tensor, message: torch.Tensor) -> float:
    p = probs.double().clamp(EPS, 1 - EPS)
    m = message.double().expand_as(p)
    return float(-(m * p.log() + (1 - m) * (1 - p).log()).mean())


def bit_accuracy(probs: torch.Tensor, message: torch.Tensor) -> float:
    m = message.expand_as(probs)
    return float(((probs > 0.5).to(m.dtype) == m).double().mean())


def per_bit_accuracy(probs: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    m = message.expand_as(probs)
    return ((probs > 0.5).to(m.dtype) == m).double().mean(0)


def matching_bits(probs: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    m = message.expand_as(probs)
    return ((probs > 0.5).to(m.dtype) == m).sum(-1)
