from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from glasssplat.camerapath.events import (
    EventThresholds,
    clip_step_features,
    label_steps,
    run_length_encode,
    smooth_features,
)

SPLITS: tuple[str, ...] = ("train", "val", "test")
_COLUMNS = ["id", "timestamps_us", "trajectory_12d"]


@dataclass
class StepData:
    feats: np.ndarray
    offsets: np.ndarray
    ids: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)

    def clip(self, i: int) -> np.ndarray:
        return self.feats[self.offsets[i] : self.offsets[i + 1]]


@dataclass
class LabelledSplit:
    events: list[np.ndarray]
    durations: list[np.ndarray]
    ids: list[str]
    step_feats: np.ndarray = field(repr=False)
    step_labels: np.ndarray = field(repr=False)

    def __len__(self) -> int:
        return len(self.events)


def split_files(root: str | Path, split: str) -> list[Path]:
    files = sorted((Path(root) / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no {split} parquet files under {root}/data; run "
            "`python -m glasssplat.data.download --what re10k_cap`"
        )
    return files


def _list_column_numpy(col: pa.ChunkedArray, width: int | None) -> tuple[np.ndarray, np.ndarray]:
    arr = col.combine_chunks()
    offsets = arr.offsets.to_numpy() - arr.offsets[0].as_py()
    values = arr.flatten()
    if width is not None:
        values = values.flatten().to_numpy(zero_copy_only=False).reshape(-1, width)
    else:
        values = values.to_numpy(zero_copy_only=False)
    return values, offsets


def compute_step_features(root: str | Path, split: str, fps: float) -> StepData:
    feats, lengths, ids = [], [], []
    for path in split_files(root, split):
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=_COLUMNS)
            traj, traj_off = _list_column_numpy(t.column("trajectory_12d"), 12)
            ts, ts_off = _list_column_numpy(t.column("timestamps_us"), None)
            for i, cid in enumerate(t.column("id").to_pylist()):
                f = clip_step_features(traj[traj_off[i] : traj_off[i + 1]],
                                       ts[ts_off[i] : ts_off[i + 1]], fps)
                feats.append(f)
                lengths.append(len(f))
                ids.append(cid)
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    return StepData(np.concatenate(feats).astype(np.float32), offsets, np.array(ids))


def load_step_features(root: str | Path, split: str, fps: float = 10.0,
                       use_cache: bool = True) -> StepData:
    cache = Path(root) / "cache" / f"steps_{split}_fps{fps:g}.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=False)
        return StepData(z["feats"], z["offsets"], z["ids"])
    data = compute_step_features(root, split, fps)
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, feats=data.feats, offsets=data.offsets, ids=data.ids)
    return data


def smoothed_features(data: StepData, window: int) -> np.ndarray:
    out = np.empty_like(data.feats, dtype=np.float64)
    for i in range(len(data)):
        a, b = data.offsets[i], data.offsets[i + 1]
        out[a:b] = smooth_features(data.feats[a:b].astype(np.float64), window)
    return out


def label_split(data: StepData, th: EventThresholds, min_events: int = 1) -> LabelledSplit:
    sm = smoothed_features(data, th.smooth_window)
    labels = label_steps(sm, th)
    events, durations, ids = [], [], []
    for i in range(len(data)):
        e, d = run_length_encode(labels[data.offsets[i] : data.offsets[i + 1]])
        if len(e) >= min_events:
            events.append(e)
            durations.append(d)
            ids.append(str(data.ids[i]))
    return LabelledSplit(events, durations, ids, sm, labels)
