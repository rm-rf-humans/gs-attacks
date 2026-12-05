from __future__ import annotations

import json
import sys
from pathlib import Path

from glasssplat.data.splits import heldout_mask


def write_splits(root: Path, out: Path, scene: str) -> tuple[int, int]:
    src = (root / scene).resolve()
    frames, angle = [], None
    for split in ("train", "val", "test"):
        meta = json.loads((src / f"transforms_{split}.json").read_text())
        angle = angle if angle is not None else meta["camera_angle_x"]
        assert abs(meta["camera_angle_x"] - angle) < 1e-9, "splits disagree on the field of view"
        for f in meta["frames"]:
            frames.append({**f, "file_path": str(src / f["file_path"])})
    held = heldout_mask(len(frames))
    dst = out / scene
    dst.mkdir(parents=True, exist_ok=True)
    train = [f for f, h in zip(frames, held) if not h]
    test = [f for f, h in zip(frames, held) if h]
    for name, fr in (("train", train), ("test", test)):
        (dst / f"transforms_{name}.json").write_text(json.dumps({"camera_angle_x": angle, "frames": fr}, indent=1))
    return len(train), len(test)


def main(argv: list[str]) -> None:
    root, out, scenes = Path(argv[0]), Path(argv[1]), argv[2:]
    for s in scenes:
        n_tr, n_te = write_splits(root, out, s)
        print(f"{s}: {n_tr} train / {n_te} held-out views -> {out / s}")


if __name__ == "__main__":
    main(sys.argv[1:])
