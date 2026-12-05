from __future__ import annotations

import math

import numpy as np
import torch


def binomial_tail(L: int, k: int, p: float = 0.5) -> float:
    return float(sum(math.comb(L, i) * p**i * (1 - p) ** (L - i) for i in range(k, L + 1)))


def binomial_threshold(L: int = 32, fpr: float = 1e-3) -> int:
    for tau in range(L + 1):
        if binomial_tail(L, tau) <= fpr:
            return tau
    return L + 1


def majority_vote(probs: torch.Tensor, n: int, generator: torch.Generator | None = None,
                  num_groups: int | None = None) -> torch.Tensor:
    N = probs.shape[0]
    if n == 1:
        return (probs > 0.5).float()
    if num_groups is None:
        perm = torch.randperm(N, generator=generator)
        G = N // n
        idx = perm[: G * n].view(G, n)
    else:
        idx = torch.stack([torch.randperm(N, generator=generator)[:n] for _ in range(num_groups)])
    votes = (probs[idx] > 0.5).float().mean(1)
    soft = probs[idx].mean(1)
    tie = votes == 0.5
    return torch.where(tie, (soft > 0.5).float(), (votes > 0.5).float())


def pooled_scores(probs: torch.Tensor, message: torch.Tensor, n: int,
                  generator: torch.Generator | None = None, num_groups: int | None = None) -> torch.Tensor:
    bits = majority_vote(probs, n, generator, num_groups)
    return (bits == message.float()).sum(-1)


def calibrate_threshold(null_scores: torch.Tensor | np.ndarray, L: int, fpr: float = 1e-3) -> int:
    s = np.asarray(null_scores).astype(int)
    for tau in range(L + 2):
        if (s >= tau).mean() <= fpr:
            return max(tau, binomial_threshold(L, fpr))
    return L + 1


def tpr_at_threshold(scores: torch.Tensor | np.ndarray, tau: int) -> float:
    return float((np.asarray(scores) >= tau).mean())
