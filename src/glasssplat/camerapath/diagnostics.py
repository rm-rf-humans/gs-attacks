from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.stats import wasserstein_distance

Seq = Sequence[int]


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {q.shape}")
    if p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("distributions must have positive mass")
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return max(0.0, 0.5 * _kl(p, m) + 0.5 * _kl(q, m))


def ngram_counts(seqs: Iterable[Seq], n: int) -> Counter:
    counts: Counter = Counter()
    for s in seqs:
        s = list(s)
        for i in range(len(s) - n + 1):
            counts[tuple(s[i : i + n])] += 1
    return counts


def counter_js(a: Counter, b: Counter) -> float:
    keys = sorted(set(a) | set(b))
    if not keys:
        return float("nan")
    pa = np.array([a.get(k, 0) for k in keys], dtype=np.float64)
    pb = np.array([b.get(k, 0) for k in keys], dtype=np.float64)
    if pa.sum() == 0 or pb.sum() == 0:
        return float("nan")
    return js_divergence(pa, pb)


def ngram_js(generated: Iterable[Seq], real: Iterable[Seq], n: int) -> float:
    return counter_js(ngram_counts(generated, n), ngram_counts(real, n))


def event_frequency_js(generated: Iterable[Seq], real: Iterable[Seq], n_events: int) -> float:
    g = np.bincount(np.concatenate([np.asarray(s, int) for s in generated]), minlength=n_events)
    r = np.bincount(np.concatenate([np.asarray(s, int) for s in real]), minlength=n_events)
    return js_divergence(g.astype(float), r.astype(float))


def unique_ngram_ratio(seqs: Iterable[Seq], n: int) -> float:
    counts = ngram_counts(seqs, n)
    total = sum(counts.values())
    return float(len(counts) / total) if total else float("nan")


def duplicate_rate(groups: Sequence[Sequence[Seq]]) -> float:
    rates = []
    for g in groups:
        if len(g) == 0:
            continue
        uniq = {tuple(s) for s in g}
        rates.append(1.0 - len(uniq) / len(g))
    return float(np.mean(rates)) if rates else float("nan")


def global_duplicate_rate(seqs: Sequence[Seq]) -> float:
    if not seqs:
        return float("nan")
    return 1.0 - len({tuple(s) for s in seqs}) / len(seqs)


def per_sample_mean(groups: Sequence[Sequence[Seq]], stat: Callable[[list[Seq]], float]) -> float:
    n = min(len(g) for g in groups)
    return float(np.mean([stat([g[j] for g in groups]) for j in range(n)]))


def levenshtein(a: Seq, b: Seq) -> int:
    a, b = list(a), list(b)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def levenshtein_to_many(query: Seq, candidates: np.ndarray) -> np.ndarray:
    q = np.asarray(query, dtype=np.int64)
    cand = np.asarray(candidates, dtype=np.int64)
    m, lc = cand.shape
    prev = np.broadcast_to(np.arange(lc + 1), (m, lc + 1)).copy()
    for i in range(1, len(q) + 1):
        cur = np.empty_like(prev)
        cur[:, 0] = i
        sub = prev[:, :-1] + (cand != q[i - 1])
        dele = prev[:, 1:] + 1
        best = np.minimum(sub, dele)
        for j in range(1, lc + 1):
            cur[:, j] = np.minimum(best[:, j - 1], cur[:, j - 1] + 1)
        prev = cur
    return prev[:, -1]


def training_windows(train_seqs: Sequence[Seq], length: int) -> np.ndarray:
    rows = []
    for s in train_seqs:
        s = np.asarray(s, dtype=np.int64)
        if len(s) < length:
            continue
        idx = np.arange(len(s) - length + 1)[:, None] + np.arange(length)[None, :]
        rows.append(s[idx])
    if not rows:
        return np.zeros((0, length), dtype=np.int64)
    return np.unique(np.concatenate(rows), axis=0)


def nearest_train_edit_distance(
    queries: Sequence[Seq], train_seqs: Sequence[Seq], max_len: int | None = None
) -> np.ndarray:
    out = np.full(len(queries), np.nan)
    by_len: dict[int, list[int]] = {}
    for i, q in enumerate(queries):
        L = min(len(q), max_len) if max_len else len(q)
        if L > 0:
            by_len.setdefault(L, []).append(i)
    for L, idxs in by_len.items():
        windows = training_windows(train_seqs, L)
        if len(windows) == 0:
            continue
        for i in idxs:
            d = levenshtein_to_many(list(queries[i])[:L], windows)
            out[i] = d.min() / L
    return out


def _edit_stats(queries: Sequence[Seq], train_seqs: Sequence[Seq], max_len: int, suffix: str = "") -> dict:
    if len(queries) == 0:
        return {f"edit_dist_nearest_train_mean{suffix}": float("nan"),
                f"edit_dist_exact_copy_rate{suffix}": float("nan"), f"edit_n{suffix}": 0}
    ed = nearest_train_edit_distance(queries, train_seqs, max_len)
    return {f"edit_dist_nearest_train_mean{suffix}": float(np.nanmean(ed)),
            f"edit_dist_exact_copy_rate{suffix}": float(np.nanmean(ed == 0)),
            f"edit_n{suffix}": int(np.sum(~np.isnan(ed)))}


def duration_wasserstein(generated: Iterable[Seq], real: Iterable[Seq]) -> float:
    g = np.concatenate([np.asarray(d, float) for d in generated])
    r = np.concatenate([np.asarray(d, float) for d in real])
    return float(wasserstein_distance(g, r))


def per_event_duration_wasserstein(
    gen_events: Sequence[Seq], gen_durs: Sequence[Seq],
    real_events: Sequence[Seq], real_durs: Sequence[Seq], n_events: int,
) -> dict[int, float]:
    ge = np.concatenate([np.asarray(s, int) for s in gen_events])
    gd = np.concatenate([np.asarray(s, float) for s in gen_durs])
    re_ = np.concatenate([np.asarray(s, int) for s in real_events])
    rd = np.concatenate([np.asarray(s, float) for s in real_durs])
    out: dict[int, float] = {}
    for k in range(n_events):
        a, b = gd[ge == k], rd[re_ == k]
        if len(a) and len(b):
            out[k] = float(wasserstein_distance(a, b))
    return out


def compare_continuations(
    gen_events: Sequence[Sequence[Seq]],
    gen_durs: Sequence[Sequence[Seq]],
    real_events: Sequence[Seq],
    real_durs: Sequence[Seq],
    train_seqs_subsample: Sequence[Seq],
    n_events: int,
    event_names: Sequence[str] | None = None,
    edit_n_queries: int = 500,
    edit_max_len: int = 30,
    rng: np.random.Generator | None = None,
    edit_long_min: int = 5,
) -> dict:
    rng = rng or np.random.default_rng(0)
    flat_e = [s for g in gen_events for s in g]
    flat_d = [s for g in gen_durs for s in g]
    names = list(event_names) if event_names else [str(k) for k in range(n_events)]

    pick = rng.choice(len(flat_e), size=min(edit_n_queries, len(flat_e)), replace=False)
    edit = _edit_stats([flat_e[i] for i in pick], train_seqs_subsample, edit_max_len)
    long_all = [i for i, s in enumerate(flat_e) if len(s) >= edit_long_min]
    long_pick = rng.choice(long_all, size=min(edit_n_queries, len(long_all)), replace=False) if long_all else []
    edit_long = _edit_stats([flat_e[i] for i in long_pick], train_seqs_subsample, edit_max_len, "_long")
    per_event = per_event_duration_wasserstein(flat_e, flat_d, real_events, real_durs, n_events)
    return {
        "event_js": event_frequency_js(flat_e, real_events, n_events),
        "bigram_js": ngram_js(flat_e, real_events, 2),
        "trigram_js": ngram_js(flat_e, real_events, 3),
        "unique_bigram_ratio": per_sample_mean(gen_events, lambda x: unique_ngram_ratio(x, 2)),
        "unique_trigram_ratio": per_sample_mean(gen_events, lambda x: unique_ngram_ratio(x, 3)),
        "duplicate_rate_within_prefix": duplicate_rate(gen_events),
        "duplicate_rate_global": per_sample_mean(gen_events, global_duplicate_rate),
        **edit,
        **edit_long,
        "duration_wasserstein": duration_wasserstein(flat_d, real_durs),
        "duration_wasserstein_per_event": {names[k]: v for k, v in per_event.items()},
        "mean_duration": float(np.mean(np.concatenate([np.asarray(d, float) for d in flat_d]))),
    }


def real_reference_stats(
    real_events: Sequence[Seq], real_durs: Sequence[Seq], train_seqs_subsample: Sequence[Seq],
    edit_max_len: int = 30, edit_long_min: int = 5,
) -> dict:
    long = [s for s in real_events if len(s) >= edit_long_min]
    return {
        "unique_bigram_ratio": unique_ngram_ratio(real_events, 2),
        "unique_trigram_ratio": unique_ngram_ratio(real_events, 3),
        "duplicate_rate_global": global_duplicate_rate(list(real_events)),
        **_edit_stats(list(real_events), train_seqs_subsample, edit_max_len),
        **_edit_stats(long, train_seqs_subsample, edit_max_len, "_long"),
        "mean_duration": float(np.mean(np.concatenate([np.asarray(d, float) for d in real_durs]))),
    }
