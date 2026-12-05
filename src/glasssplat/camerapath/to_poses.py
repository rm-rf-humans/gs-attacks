from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from glasssplat.camerapath.events import EVENTS, FEATURES, EventThresholds, event_ids, rotation_from_yaw_pitch


def compute_step_stats(step_feats: np.ndarray, step_labels: np.ndarray, th: EventThresholds) -> dict:
    stats: dict = {"fps": th.fps, "t_ref": th.t_ref, "translation_unit": "t_ref",
                   "rotation_unit": "rad", "events": {}}
    for k, name in enumerate(EVENTS):
        sel = step_feats[step_labels == k]
        med = np.median(sel, axis=0) if len(sel) else np.zeros(len(FEATURES))
        entry = {f: float(v) for f, v in zip(FEATURES, med)}
        for f in ("tx", "ty", "tz"):
            entry[f] /= th.t_ref
        entry["n_steps"] = int(len(sel))
        stats["events"][name] = entry
    return stats


def save_step_stats(stats: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(stats, indent=2))


def load_step_stats(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def step_transform(stats_entry: dict, scale: float) -> np.ndarray:
    rel = np.eye(4)
    rel[:3, :3] = rotation_from_yaw_pitch(stats_entry["yaw"], stats_entry["pitch"])
    rel[:3, 3] = scale * np.array([stats_entry["tx"], stats_entry["ty"], stats_entry["tz"]])
    return rel


def events_to_poses(
    events: Sequence[int | str],
    durations: Sequence[int],
    start_c2w: np.ndarray,
    step_stats: dict,
    scale: float,
) -> np.ndarray:
    ids = event_ids(events)
    durations = np.asarray(durations, dtype=np.int64)
    if len(ids) != len(durations):
        raise ValueError("events and durations must have the same length")
    start = np.asarray(start_c2w, dtype=np.float64)
    if start.shape != (4, 4):
        raise ValueError(f"start_c2w must be 4x4, got {start.shape}")
    rels = [step_transform(step_stats["events"][EVENTS[k]], scale) for k in range(len(EVENTS))]
    poses = [start]
    for k, d in zip(ids, durations):
        for _ in range(int(d)):
            poses.append(poses[-1] @ rels[k])
    return np.stack(poses)
