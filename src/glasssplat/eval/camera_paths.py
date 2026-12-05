from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from glasssplat.camerapath.to_poses import events_to_poses
from glasssplat.data.cameras import Camera
from glasssplat.data.nerf_synthetic import SceneData


@dataclass
class PathSpec:
    max_steps: int = 60
    every: int = 3
    scale_frac: float = 0.01
    n_paths: int = 20
    model: str = "gru"


def generated_continuations(paths_json: dict, model: str) -> list[tuple[list[str], list[int]]]:
    out = []
    for p in paths_json["paths"]:
        if p["model"] != model:
            continue
        ev, du = p["events"][p["prefix_len"]:], p["durations"][p["prefix_len"]:]
        if ev:
            out.append((ev, du))
    return out


def path_cameras(scene: SceneData, paths_json: dict, spec: PathSpec) -> list[list[Camera]]:
    conts = generated_continuations(paths_json, spec.model)[: spec.n_paths]
    starts = scene.heldout_idx
    out = []
    for i, (ev, du) in enumerate(conts):
        start = scene.cameras[starts[(i * 7) % len(starts)]]
        poses = events_to_poses(ev, du, start.c2w, paths_json["step_stats"], spec.scale_frac * scene.extent)
        poses = poses[: spec.max_steps + 1: spec.every]
        out.append([start.with_pose(P, f"path{i}_f{k}") for k, P in enumerate(poses)])
    return out


def path_lengths(paths: list[list[Camera]]) -> list[float]:
    return [float(np.linalg.norm(np.diff(np.stack([c.center for c in p]), axis=0), axis=1).sum()) for p in paths]
