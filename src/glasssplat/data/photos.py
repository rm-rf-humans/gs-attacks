from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from glasssplat.data.splits import DATASET_OF

IMG_EXT = {".png", ".jpg", ".jpeg", ".JPG", ".PNG"}


def scene_image_paths(data_root: Path, scene: str) -> list[Path]:
    ds = DATASET_OF[scene]
    if ds == "nerf_synthetic":
        base = data_root / "nerf_synthetic" / scene
        paths = [p for s in ("train", "val", "test") for p in sorted((base / s).glob("r_*.png"))
                 if "depth" not in p.name and "normal" not in p.name]
    else:
        base = data_root / "mipnerf360" / scene / "images"
        paths = sorted(p for p in base.iterdir() if p.suffix in IMG_EXT)
    if not paths:
        raise FileNotFoundError(f"no images for scene {scene} under {base}")
    return paths


@lru_cache(maxsize=4096)
def _load_photo_u8(path: Path, max_side: int) -> np.ndarray:
    cache = path.parent / f".cache_{max_side}" / f"{path.name}.npy"
    if cache.exists():
        return np.load(cache)
    img = (load_photo(path, max_side) * 255).round().astype(np.uint8)
    try:
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, img)
        os.replace(tmp, cache)   # atomic: concurrent runs never read a partial file
    except OSError:
        pass
    return img


def load_photos_u8(paths: list[Path], max_side: int, workers: int = 16) -> list[np.ndarray]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda p: _load_photo_u8(p, max_side), paths))


def load_photo(path: Path, max_side: int, bg=(1.0, 1.0, 1.0)) -> np.ndarray:
    img = Image.open(path)
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.LANCZOS)
    if img.mode == "RGBA":
        a = np.asarray(img, dtype=np.float32) / 255.0
        return a[..., :3] * a[..., 3:] + np.asarray(bg, np.float32) * (1 - a[..., 3:])
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


class GPUCropSampler:
    def __init__(self, paths: list[Path], device: torch.device, crop: int = 128, max_side: int = 400,
                 min_scale: float = 0.35, seed: int = 0):
        self.images = [torch.from_numpy(a).permute(2, 0, 1).to(device) for a in load_photos_u8(paths, max_side)]
        self.crop, self.min_scale = crop, min_scale
        self.rng = np.random.default_rng(seed)

    def sample(self, batch: int) -> torch.Tensor:
        out = []
        for _ in range(batch):
            img = self.images[self.rng.integers(len(self.images))]
            _, H, W = img.shape
            side = int(min(H, W) * self.rng.uniform(self.min_scale, 1.0))
            y = self.rng.integers(0, H - side + 1); x = self.rng.integers(0, W - side + 1)
            patch = img[None, :, y:y + side, x:x + side].float() / 255.0
            patch = torch.nn.functional.interpolate(patch, size=(self.crop, self.crop), mode="bilinear",
                                                    antialias=True, align_corners=False)
            if self.rng.random() < 0.5:
                patch = patch.flip(-1)
            out.append(patch)
        return torch.cat(out).clamp_(0, 1)


class CropDataset(Dataset):
    def __init__(self, paths: list[Path], crop: int = 128, max_side: int = 400,
                 min_scale: float = 0.35, length: int = 100_000, seed: int = 0):
        self.images = [torch.from_numpy(a).permute(2, 0, 1) for a in load_photos_u8(paths, max_side)]
        self.crop, self.min_scale, self.length = crop, min_scale, length
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = self.images[self.rng.integers(len(self.images))]
        _, H, W = img.shape
        side = int(min(H, W) * self.rng.uniform(self.min_scale, 1.0))
        y = self.rng.integers(0, H - side + 1); x = self.rng.integers(0, W - side + 1)
        patch = img[:, y:y + side, x:x + side].float()[None] / 255.0
        patch = torch.nn.functional.interpolate(patch, size=(self.crop, self.crop), mode="bilinear",
                                                antialias=True, align_corners=False)[0]
        if self.rng.random() < 0.5:
            patch = patch.flip(-1)
        return patch.clamp(0, 1)
