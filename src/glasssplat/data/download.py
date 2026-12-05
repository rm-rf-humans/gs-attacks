"""Download the public datasets used by the project from Hugging Face mirrors.

NeRF Synthetic   -> pablovela5620/nerf-synthetic-mirror (official Blender renders)
RealEstate10K-Cap -> yhz-linearalgebra/RealEstate10K-Cap (camera trajectories only)
Mip-NeRF 360      -> nvs-bench/mipnerf360 (full-resolution photos + COLMAP)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from glasssplat.data.splits import ALL_NERF_SYNTHETIC, ALL_MIPNERF360

NERF_SYNTHETIC_REPO = "pablovela5620/nerf-synthetic-mirror"
NERF_SYNTHETIC_ZIP_REPO = "XayahHina/nerf_synthetic"
RE10K_CAP_REPO = "yhz-linearalgebra/RealEstate10K-Cap"
MIPNERF360_REPO = "nvs-bench/mipnerf360"


def download_nerf_synthetic_zip(root: Path, scenes: list[str]) -> Path:
    import zipfile

    from huggingface_hub import hf_hub_download

    out = root / "nerf_synthetic"
    zpath = hf_hub_download(NERF_SYNTHETIC_ZIP_REPO, "nerf_synthetic.zip", repo_type="dataset",
                            local_dir=root / "raw")
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            parts = Path(name).parts
            if "__MACOSX" in parts or name.endswith("/"):
                continue
            rel = Path(*parts[parts.index("nerf_synthetic") + 1:]) if "nerf_synthetic" in parts else Path(name)
            if not rel.parts or rel.parts[0] not in scenes or "depth" in rel.name or "normal" in rel.name:
                continue
            dst = out / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(name))
    return out


def download_nerf_synthetic(root: Path, scenes: list[str]) -> Path:
    out = root / "nerf_synthetic"
    patterns = [f"{s}/*" for s in scenes] + [f"{s}/**" for s in scenes]
    snapshot_download(
        NERF_SYNTHETIC_REPO,
        repo_type="dataset",
        local_dir=out,
        allow_patterns=patterns,
        ignore_patterns=["*depth*", "*normal*", "trained/**"],
        max_workers=16,
    )
    return out


def download_re10k_cap(root: Path) -> Path:
    out = root / "re10k_cap"
    snapshot_download(
        RE10K_CAP_REPO,
        repo_type="dataset",
        local_dir=out,
        allow_patterns=["data/*.parquet", "README.md"],
        max_workers=8,
    )
    return out


def download_mipnerf360(root: Path, scenes: list[str]) -> Path:
    out = root / "mipnerf360"
    patterns = [f"{s}/images/*" for s in scenes] + [f"{s}/sparse/0/*" for s in scenes]
    snapshot_download(
        MIPNERF360_REPO, repo_type="dataset", local_dir=out, allow_patterns=patterns, max_workers=16
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--what", nargs="+", default=["nerf_synthetic", "re10k_cap"],
                    choices=["nerf_synthetic", "re10k_cap", "mipnerf360"])
    ap.add_argument("--nerf-scenes", nargs="+", default=ALL_NERF_SYNTHETIC)
    ap.add_argument("--mip-scenes", nargs="+", default=ALL_MIPNERF360)
    ap.add_argument("--no-zip", dest="zip", action="store_false",
                    help="download NeRF Synthetic file by file instead of the single zip")
    args = ap.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)
    if "nerf_synthetic" in args.what:
        fetch = download_nerf_synthetic_zip if args.zip else download_nerf_synthetic
        print("NeRF Synthetic ->", fetch(args.root, args.nerf_scenes))
    if "re10k_cap" in args.what:
        print("RealEstate10K-Cap ->", download_re10k_cap(args.root))
    if "mipnerf360" in args.what:
        print("Mip-NeRF 360 ->", download_mipnerf360(args.root, args.mip_scenes))


if __name__ == "__main__":
    main()
