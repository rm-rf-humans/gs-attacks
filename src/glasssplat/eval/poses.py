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
