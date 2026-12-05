from __future__ import annotations

import numpy as np

from glasssplat.data.cameras import Camera, look_at


def random_sphere_poses(template: Camera, n: int, radius: float, seed: int = 0,
                        min_elev_deg: float = 5.0, max_elev_deg: float = 85.0,
                        radius_jitter: float = 0.1) -> list[Camera]:
    rng = np.random.default_rng(seed)
    cams = []
    for i in range(n):
        az = rng.uniform(0, 2 * np.pi)
        el = np.deg2rad(rng.uniform(min_elev_deg, max_elev_deg))
        r = radius * (1 + rng.uniform(-radius_jitter, radius_jitter))
        eye = r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        cams.append(template.with_pose(look_at(eye, np.zeros(3), np.array([0, 0, 1.0])), f"rand{i}"))
    return cams


def distance_to_nearest(cams: list[Camera], ref: list[Camera]) -> np.ndarray:
    a = np.stack([c.center for c in cams]); b = np.stack([c.center for c in ref])
    return np.linalg.norm(a[:, None] - b[None], axis=-1).min(1)


def jittered_poses(cams: list[Camera], n: int, extent: float, seed: int = 0, max_rot_deg: float = 10.0,
                   max_shift: float = 0.05) -> list[Camera]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        base = cams[rng.integers(len(cams))]
        axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
        ang = np.deg2rad(rng.uniform(0, max_rot_deg))
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx
        c2w = base.c2w.copy()
        c2w[:3, :3] = c2w[:3, :3] @ R
        c2w[:3, 3] += rng.uniform(-1, 1, 3) * max_shift * extent
        out.append(base.with_pose(c2w, f"jit{i}"))
    return out


def jitter_cameras(cams: list[Camera], rng: np.random.Generator, max_rot_deg: float, max_shift: float,
                   extent: float) -> list[Camera]:
    out = []
    for i, base in enumerate(cams):
        axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
        ang = np.deg2rad(rng.uniform(0, max_rot_deg))
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        c2w = base.c2w.copy()
        c2w[:3, :3] = c2w[:3, :3] @ (np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx)
        c2w[:3, 3] += rng.uniform(-1, 1, 3) * max_shift * extent
        out.append(base.with_pose(c2w, f"{base.name}_j{i}"))
    return out


def random_eval_poses(scene, n: int, seed: int = 0) -> list[Camera]:
    if scene.meta.get("source") == "mipnerf360":
        return jittered_poses([scene.cameras[i] for i in scene.train_idx], n, scene.extent, seed)
    return random_sphere_poses(scene.cameras[0], n, scene.extent, seed=seed)
