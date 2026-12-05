from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from glasssplat.data.cameras import Camera, camera_from_fov
from glasssplat.data.splits import heldout_mask


@dataclass
class SceneData:
    name: str
    cameras: list[Camera]
    images: np.ndarray
    heldout: list[bool]
    background: tuple[float, float, float] = (1.0, 1.0, 1.0)
    extent: float = 1.0
    meta: dict = field(default_factory=dict)

    @property
    def train_idx(self) -> list[int]:
        return [i for i, h in enumerate(self.heldout) if not h]

    @property
    def heldout_idx(self) -> list[int]:
        return [i for i, h in enumerate(self.heldout) if h]


def _load_rgba(path: Path, size: int | None, bg: np.ndarray) -> np.ndarray:
    img = Image.open(path).convert("RGBA")
    if size is not None and img.size[0] != size:
        img = img.resize((size, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    return a[..., :3] * a[..., 3:] + bg * (1 - a[..., 3:])


def load_split(root: Path, split: str, size: int | None, bg: np.ndarray) -> tuple[list[Camera], list[np.ndarray]]:
    meta = json.loads((root / f"transforms_{split}.json").read_text())
    cams, imgs = [], []
    for fr in meta["frames"]:
        path = root / (fr["file_path"].lstrip("./") + ".png")
        img = _load_rgba(path, size, bg)
        H, W = img.shape[:2]
        cams.append(camera_from_fov(np.array(fr["transform_matrix"]), meta["camera_angle_x"], W, H, path.stem))
        imgs.append(img)
    return cams, imgs


def load_nerf_synthetic(root: str | Path, scene: str, size: int = 400,
                        splits: tuple[str, ...] = ("train", "val", "test"),
                        background=(1.0, 1.0, 1.0)) -> SceneData:
    root = Path(root) / scene
    bg = np.asarray(background, dtype=np.float32)
    cams, imgs = [], []
    for s in splits:
        c, i = load_split(root, s, size, bg)
        cams += c; imgs += i
    centers = np.stack([c.center for c in cams])
    return SceneData(scene, cams, np.stack(imgs), heldout_mask(len(cams)), tuple(background),
                     float(np.linalg.norm(centers, axis=1).mean()), {"source": "nerf_synthetic"})
