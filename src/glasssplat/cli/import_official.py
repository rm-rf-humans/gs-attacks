"""``glasssplat import-official``: bring results of the original 3DGS / GuardSplat code into our pipeline.

* ``--decoder-pkl``: GuardSplat's ``CLIP-MsgDecoder-<L>.pkl`` (official make_decoder.py) ->
  ``outputs/decoders/guardsplat/decoder.pt`` and ``messages.pt`` (the messages the decoder
  was trained on; GuardSplat draws the owner message from them).
* ``--scenes-root``: 3DGS scenes trained with graphdeco's train.py ->
  ``outputs/scenes/<scene>/clean.pt`` and ``metrics.json`` (held-out PSNR with our renderer,
  training time for the attack-cost ratio).
* ``--wm-root``: scenes watermarked with GuardSplat's run_watermark.py (clean PLY + learned SH
  offsets + message.txt) -> ``outputs/runs/guardsplat/<scene>/m0_s0/`` evaluated exactly like
  our own embeddings, plus bit accuracy on GuardSplat's own test cameras as a fidelity check
  of the import (it should match the official evaluation log).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from glasssplat.cli.common import Context, base_parser, make_context
from glasssplat.cli.embed import evaluate_marked, quality
from glasssplat.data.cameras import camera_from_fov
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.ply import load_graphdeco_ply
from glasssplat.metrics.bits import bit_accuracy
from glasssplat.utils.logging import read_json, write_json
from glasssplat.watermark.decoders.guardsplat import GuardSplatDecoder
from glasssplat.watermark.stage1 import load_decoder, write_decoder


def import_decoder(ctx: Context, pkl: Path, name: str = "guardsplat") -> None:
    dec, extra = GuardSplatDecoder.from_official(pkl)
    write_decoder(dec, name, {"bits": dec.bits}, ctx.decoder_path(name))
    msgs = torch.stack([m for _, m in extra["data"]]).float()
    torch.save(msgs, ctx.decoder_dir(name) / "messages.pt")
    write_json(ctx.decoder_dir(name) / "metrics.json", {"decoder": name, "source": str(pkl), "bits": dec.bits,
                                                        "params": dec.num_parameters(), "messages": len(msgs)})
    print(f"[import] decoder {name}: {dec.bits} bits, {len(msgs)} training messages")


def scene_ply(root: Path, scene: str, iteration: int = 30000) -> Path:
    return root / scene / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"


def import_scene(ctx: Context, root: Path, scene: str) -> None:
    clean = load_graphdeco_ply(scene_ply(root, scene), ctx.device)
    clean.save(ctx.clean_path(scene))
    data = ctx.load_scene(scene)
    held = [data.cameras[i] for i in data.heldout_idx]
    gt = torch.from_numpy(data.images[data.heldout_idx]).permute(0, 3, 1, 2)
    q = quality(clean, gt, held, data.background)
    secs_f = root / scene / "train_seconds.txt"
    res = {"scene": scene, "source": "graphdeco 3DGS (472689c), 30k iterations", "n_gaussians": len(clean),
           "floats_per_gaussian": clean.num_floats_per_gaussian(), "heldout_psnr": q["psnr"],
           "heldout_ssim": q["ssim"], "seconds": float(secs_f.read_text()) if secs_f.exists() else float("nan"),
           "train_psnr": float("nan"), "train_ssim": float("nan")}
    write_json(ctx.scene_dir(scene) / "metrics.json", res)
    print(f"[import] scene {scene}: {len(clean)} Gaussians, held-out PSNR {q['psnr']:.2f} dB")


def guardsplat_blender_cameras(template, n: int = 200, radius: float = 4.031128874, phi_deg: float = -30.0):
    def trans_t(t):
        m = np.eye(4); m[2, 3] = t; return m

    def rot_phi(p):
        return np.array([[1, 0, 0, 0], [0, np.cos(p), -np.sin(p), 0], [0, np.sin(p), np.cos(p), 0], [0, 0, 0, 1]])

    def rot_theta(t):
        return np.array([[np.cos(t), 0, -np.sin(t), 0], [0, 1, 0, 0], [np.sin(t), 0, np.cos(t), 0], [0, 0, 0, 1]])

    flip = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    cams = []
    for i, th in enumerate(np.linspace(-180.0, 180.0, n)):
        c2w = flip @ rot_theta(th / 180 * np.pi) @ rot_phi(phi_deg / 180 * np.pi) @ trans_t(radius)
        cams.append(template.with_pose(c2w, f"gs{i}"))
    return cams


def import_watermarked(ctx: Context, scenes_root: Path, wm_root: Path, scene: str, name: str = "guardsplat") -> None:
    wdir = wm_root / scene
    clean = load_graphdeco_ply(scene_ply(scenes_root, scene), ctx.device)
    off = torch.load(sorted(wdir.glob("sh_offset_*.pkl"))[-1], map_location=ctx.device, weights_only=True)
    marked = clean.clone()
    marked.params["sh0"].data += off["features_dc"].to(marked.params["sh0"])
    marked.params["shN"].data += off["features_rest"].to(marked.params["shN"])
    message = torch.tensor([int(b) for b in (wdir / "message.txt").read_text().strip()]).float()
    dec = load_decoder(ctx.decoder_path(name), ctx.device)
    secs_f = wdir / "wm_seconds.txt"
    extra = {"embed_source": "official", "embed_seconds": float(secs_f.read_text()) if secs_f.exists() else float("nan")}
    data = ctx.load_scene(scene)
    if data.meta.get("source") == "nerf_synthetic":
        from glasssplat.eval.verify import decode_cameras
        tmpl = camera_from_fov(np.eye(4), 2 * math.atan(data.cameras[0].width / (2 * data.cameras[0].fx)),
                               data.cameras[0].width, data.cameras[0].height)
        probs = decode_cameras(marked, guardsplat_blender_cameras(tmpl), dec, ctx.device, data.background)
        extra["official_test_cams_bit_acc"] = bit_accuracy(probs, message)
    run_dir = ctx.run_dir(name, scene, 0, 0)
    res = evaluate_marked(ctx, name, scene, 0, 0, marked, message, dec, run_dir, extra)
    print(f"[import] {name}/{scene}: official-camera BA {res.get('official_test_cams_bit_acc', float('nan')):.3f}")


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--decoder-pkl", type=Path)
    ap.add_argument("--scenes-root", type=Path, help="graphdeco model dirs: <root>/<scene>/point_cloud/...")
    ap.add_argument("--wm-root", type=Path, help="GuardSplat --sdir dirs: <root>/<scene>/sh_offset_*.pkl")
    ap.add_argument("--scenes", nargs="*", default=[])
    ap.add_argument("--wm-scenes", nargs="*", default=[])
    args = ap.parse_args(argv)
    ctx = make_context(args)
    if args.decoder_pkl:
        import_decoder(ctx, args.decoder_pkl)
    for scene in args.scenes:
        import_scene(ctx, args.scenes_root, scene)
    for scene in args.wm_scenes:
        import_watermarked(ctx, args.scenes_root, args.wm_root, scene)


if __name__ == "__main__":
    main()
