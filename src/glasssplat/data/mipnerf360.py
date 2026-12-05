from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from glasssplat.data.cameras import GL_TO_CV, Camera
from glasssplat.data.colmap import read_cameras_bin, read_images_bin
from glasssplat.data.nerf_synthetic import SceneData
from glasssplat.data.splits import heldout_mask


def _load_rgb(path: Path, size: tuple[int, int]) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if img.size != size:
        img = img.resize(size, Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def load_mipnerf360(root: str | Path, scene: str, downscale: float = 2.0) -> SceneData:
    base = Path(root) / scene
    sparse = base / "sparse" / "0" if (base / "sparse" / "0").exists() else base / "sparse"
    cams = read_cameras_bin(sparse / "cameras.bin")
    images = sorted(read_images_bin(sparse / "images.bin").values(), key=lambda im: im.name)
    img_dir = base / "images"

    out_cams, sizes = [], []
    for im in images:
        cc = cams[im.camera_id]
        W0, H0 = Image.open(img_dir / im.name).size
        W, H = round(W0 / downscale), round(H0 / downscale)
        sx, sy = W / cc.width, H / cc.height
        fx, fy, cx, cy = cc.fx_fy_cx_cy
        c2w = np.linalg.inv(im.w2c()) @ GL_TO_CV
        out_cams.append(Camera(c2w, fx * sx, fy * sy, cx * sx, cy * sy, W, H, Path(im.name).stem))
        sizes.append((W, H))
    if len(set(sizes)) != 1:
        raise ValueError(f"{scene}: images of different sizes {set(sizes)}")

    cache = base / ".cache" / f"images_ds{downscale:g}.npy"
    if cache.exists():
        imgs = np.load(cache)
    else:
        with ThreadPoolExecutor(16) as ex:
            imgs = np.stack(list(ex.map(lambda im: _load_rgb(img_dir / im.name, sizes[0]), images)))
        try:
            cache.parent.mkdir(exist_ok=True)
            tmp = cache.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(tmp, imgs)
            os.replace(tmp, cache)
        except OSError:
            pass
    centers = np.stack([c.center for c in out_cams])
    center = centers.mean(0)
    return SceneData(scene, out_cams, imgs, heldout_mask(len(out_cams)), (0.0, 0.0, 0.0),
                     float(np.linalg.norm(centers - center, axis=1).mean()),
                     {"source": "mipnerf360", "center": center.tolist(), "downscale": downscale,
                      "points3d": str(sparse / "points3D.bin")})
