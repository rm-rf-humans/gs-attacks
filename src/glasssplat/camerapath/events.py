from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

EVENTS: tuple[str, ...] = (
    "still", "forward", "backward", "left", "right", "up", "down",
    "turn_left", "turn_right", "tilt_up", "tilt_down",
)
EVENT_TO_ID: dict[str, int] = {e: i for i, e in enumerate(EVENTS)}
N_EVENTS: int = len(EVENTS)

FEATURES: tuple[str, ...] = ("tx", "ty", "tz", "yaw", "pitch")

_AXES: tuple[tuple[int, str, str], ...] = (
    (2, "backward", "forward"),   # +Z is backwards in OpenGL camera coordinates
    (0, "right", "left"),
    (1, "up", "down"),
    (3, "turn_left", "turn_right"),
    (4, "tilt_up", "tilt_down"),
)


def traj12_to_c2w(traj: np.ndarray) -> np.ndarray:
    traj = np.asarray(traj, dtype=np.float64).reshape(-1, 12)
    c0 = traj[:, 6:9]
    c0 = c0 / np.linalg.norm(c0, axis=1, keepdims=True)
    c1 = traj[:, 9:12]
    c1 = c1 - np.sum(c1 * c0, axis=1, keepdims=True) * c0
    c1 = c1 / np.linalg.norm(c1, axis=1, keepdims=True)
    c2 = np.cross(c0, c1)
    c2w = np.tile(np.eye(4), (len(traj), 1, 1))
    c2w[:, :3, 0], c2w[:, :3, 1], c2w[:, :3, 2] = c0, c1, c2
    c2w[:, :3, 3] = traj[:, :3]
    return c2w


def yaw_pitch_from_rotation(r_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = -r_rel[..., :, 2]
    yaw = np.arctan2(-f[..., 0], -f[..., 2])
    pitch = np.arctan2(f[..., 1], np.hypot(f[..., 0], f[..., 2]))
    return yaw, pitch


def rotation_from_yaw_pitch(yaw: float, pitch: float) -> np.ndarray:
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    return ry @ rx


def subsample_indices(timestamps_us: Sequence[int], fps: float) -> np.ndarray:
    ts = np.asarray(timestamps_us, dtype=np.float64)
    if len(ts) < 2:
        return np.arange(len(ts))
    period = 1e6 / fps
    grid = ts[0] + period * np.arange(int(np.floor((ts[-1] - ts[0]) / period)) + 1)
    pos = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
    nearest = np.where(grid - ts[pos - 1] <= ts[pos] - grid, pos - 1, pos)
    return np.unique(nearest)


def step_features(c2w: np.ndarray, timestamps_us: Sequence[int] | None = None,
                  fps: float = 10.0) -> np.ndarray:
    c2w = np.asarray(c2w, dtype=np.float64)
    if len(c2w) < 2:
        return np.zeros((0, len(FEATURES)))
    r = c2w[:, :3, :3]
    dp = c2w[1:, :3, 3] - c2w[:-1, :3, 3]
    t_local = np.einsum("nji,nj->ni", r[:-1], dp)
    r_rel = np.einsum("nji,njk->nik", r[:-1], r[1:])
    yaw, pitch = yaw_pitch_from_rotation(r_rel)
    feats = np.concatenate([t_local, yaw[:, None], pitch[:, None]], axis=1)
    if timestamps_us is not None:
        dt = np.diff(np.asarray(timestamps_us, dtype=np.float64)) / 1e6
        feats = feats * ((1.0 / fps) / np.maximum(dt, 1e-6))[:, None]
    return feats


def smooth_features(feats: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(feats) == 0:
        return feats
    kernel = np.ones(window)
    num = np.stack([np.convolve(feats[:, j], kernel, mode="same") for j in range(feats.shape[1])], 1)
    den = np.convolve(np.ones(len(feats)), kernel, mode="same")[:, None]
    return num / den


def clip_step_features(traj12: np.ndarray, timestamps_us: Sequence[int], fps: float = 10.0) -> np.ndarray:
    idx = subsample_indices(timestamps_us, fps)
    c2w = traj12_to_c2w(traj12)[idx]
    ts = np.asarray(timestamps_us)[idx]
    return step_features(c2w, ts, fps)


@dataclass
class EventThresholds:
    t_ref: float
    r_ref: float
    still: float
    still_quantile: float
    smooth_window: int
    fps: float

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "EventThresholds":
        return cls(**json.loads(Path(path).read_text()))


def motion_scores(feats: np.ndarray, t_ref: float, r_ref: float) -> np.ndarray:
    cols = [feats[:, c] / (t_ref if c < 3 else r_ref) for c, _, _ in _AXES]
    return np.abs(np.stack(cols, axis=1))


def fit_thresholds(train_feats: np.ndarray, still_quantile: float = 0.1,
                   smooth_window: int = 3, fps: float = 10.0) -> EventThresholds:
    t_ref = float(np.median(np.linalg.norm(train_feats[:, :3], axis=1)))
    r_ref = float(np.median(np.hypot(train_feats[:, 3], train_feats[:, 4])))
    scores = motion_scores(train_feats, t_ref, r_ref).max(axis=1)
    still = float(np.quantile(scores, still_quantile))
    return EventThresholds(t_ref, r_ref, still, still_quantile, smooth_window, fps)


def label_steps(feats: np.ndarray, th: EventThresholds) -> np.ndarray:
    if len(feats) == 0:
        return np.zeros(0, dtype=np.int64)
    scores = motion_scores(feats, th.t_ref, th.r_ref)
    axis = scores.argmax(axis=1)
    pos_ids = np.array([EVENT_TO_ID[p] for _, p, _ in _AXES])
    neg_ids = np.array([EVENT_TO_ID[n] for _, _, n in _AXES])
    cols = np.array([c for c, _, _ in _AXES])
    signed = feats[np.arange(len(feats)), cols[axis]]
    labels = np.where(signed >= 0, pos_ids[axis], neg_ids[axis])
    labels[scores.max(axis=1) < th.still] = EVENT_TO_ID["still"]
    return labels.astype(np.int64)


def run_length_encode(labels: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) == 0:
        return labels, labels.copy()
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    durations = np.diff(np.r_[starts, len(labels)])
    return labels[starts], durations.astype(np.int64)


def run_length_decode(events: Sequence[int], durations: Sequence[int]) -> np.ndarray:
    return np.repeat(np.asarray(events, dtype=np.int64), np.asarray(durations, dtype=np.int64))


def label_clip(feats: np.ndarray, th: EventThresholds) -> tuple[np.ndarray, np.ndarray]:
    return run_length_encode(label_steps(smooth_features(feats, th.smooth_window), th))


def event_ids(events: Sequence[int | str]) -> np.ndarray:
    return np.array([EVENT_TO_ID[e] if isinstance(e, str) else int(e) for e in events], dtype=np.int64)
