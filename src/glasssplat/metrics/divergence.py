from __future__ import annotations

import numpy as np


def js_divergence(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    p = np.asarray(p, dtype=float); q = np.asarray(q, dtype=float)
    p = p / p.sum(); q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * (np.log(a[mask] / b[mask]) / np.log(base))).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def score_histogram(scores, L: int = 32) -> np.ndarray:
    return np.bincount(np.asarray(scores).astype(int), minlength=L + 1)[: L + 1]
