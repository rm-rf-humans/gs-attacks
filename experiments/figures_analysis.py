"""Analysis figures that need the trained scenes and decoders (message 0, seed 0 unless noted).

    python experiments/figures_analysis.py --config configs/final.yaml --out figures

Writes images plus ``analysis.json`` (per-view quality and accuracy, attack progress) and
``allviews.npz`` (decoder outputs for every camera) for experiments/figures_charts.py.
"""

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import torch
from figures_render import draw_lines, frustum, orbit, project, save, shoot

from glasssplat.attacks.image_edits import IMAGE_EDITS
from glasssplat.attacks.scene_edits import SCENE_EDITS
from glasssplat.attacks.whitebox import WhiteBoxConfig, whitebox_attack
from glasssplat.cli.common import base_parser, make_context
from glasssplat.data.cameras import camera_from_fov, look_at
from glasssplat.data.photos import load_photos_u8, scene_image_paths
from glasssplat.eval.verify import decode_cameras
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render
from glasssplat.metrics.bits import bit_accuracy
from glasssplat.utils.seed import seed_everything
from glasssplat.watermark.distortions import center_crop_resize, gaussian_blur
from glasssplat.watermark.jpeg import jpeg
from glasssplat.watermark.stage1 import Stage1Config, build_encoder, load_decoder

DECS = ["spread_spectrum", "cnn", "vit"]
ACC = matplotlib.colors.LinearSegmentedColormap.from_list("acc", ["#B3261E", "#E9B44C", "#1F5FD6"])
HEAT = matplotlib.colormaps["inferno"]


def psnr(a, b):
    return float(-10 * math.log10(max(1e-12, np.mean((a - b) ** 2))))


def overview(data, w=1400, h=1080):
    """Camera above the capture rig: z-up objects, or the mean camera-up axis for COLMAP scenes."""
    C = np.stack([c.center for c in data.cameras])
    if data.meta.get("source") == "nerf_synthetic":
        return orbit(-58, 20, 13.5, w, h, 0.62, (0, 0, 1.3)), None, 0.28
    inv = [np.linalg.inv(c.viewmat)[:3, :3] for c in data.cameras]
    up = -np.mean([R[:, 1] for R in inv], 0); up /= np.linalg.norm(up)
    F = np.stack([R[:, 2] for R in inv])
    A = sum(np.eye(3) - np.outer(f, f) for f in F)                      # point closest to all viewing rays
    focus = np.linalg.solve(A, sum((np.eye(3) - np.outer(f, f)) @ c for f, c in zip(F, C)))
    R = np.median(np.linalg.norm(C - focus, axis=1))
    side = np.cross(up, [1.0, 0, 0]); side /= np.linalg.norm(side)
    eye = focus + R * (3.0 * side + 3.0 * up)
    return camera_from_fov(look_at(eye, focus, up), 0.62, w, h), (focus, 1.15 * R), 0.09 * R


def recolour(model, value):
    """Every Gaussian painted with the heat map of ``value`` in [0, 1]."""
    c = model.clone()
    rgb = torch.tensor(HEAT(value.cpu().numpy())[:, :3], dtype=torch.float32, device=value.device)
    c.params["shN"].data.zero_()
    c.params["sh0"].data[:] = ((rgb - 0.5) / 0.28209479177387814).reshape(c.params["sh0"].shape)
    return c


def colour_change(a, b):
    d = torch.cat([(a.params[k].data - b.params[k].data).reshape(len(a), -1) for k in ("sh0", "shN")], 1)
    return d.norm(dim=1)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    ctx = make_context(args)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    want = lambda n: not args.only or n in args.only                              # noqa: E731
    load = lambda p: GaussianModel.load(p, ctx.device)                            # noqa: E731
    run = lambda d, s, seed=0: ctx.run_dir(d, s, 0, seed)                         # noqa: E731
    js = out / "analysis.json"
    J = json.loads(js.read_text()) if js.exists() else {}
    dec = {d: load_decoder(ctx.decoder_path(d), ctx.device) for d in DECS}
    msg = lambda d, s: torch.load(run(d, s) / "message.pt", weights_only=True)    # noqa: E731

    if want("stage1"):
        cfg = Stage1Config(decoder="vit")
        enc = build_encoder(cfg, dec["vit"]).to(ctx.device)
        enc.load_state_dict(torch.load(ctx.decoder_dir("vit") / "encoder.pt", map_location=ctx.device, weights_only=True))
        enc.strength = cfg.strength_end
        enc.eval()
        photo = load_photos_u8(scene_image_paths(ctx.data_root, "bonsai")[:1], 512)[0]
        y, x = (photo.shape[0] - 256) // 2, (photo.shape[1] - 256) // 2
        t = torch.tensor(photo[y:y + 256, x:x + 256], dtype=torch.float32).permute(2, 0, 1)[None] / 255
        t = torch.nn.functional.interpolate(t, size=(128, 128), mode="area").to(ctx.device)
        m = torch.randint(0, 2, (1, 32), generator=torch.Generator().manual_seed(0)).float().to(ctx.device)
        with torch.no_grad():
            e = enc(t, m).clamp(0, 1)
            J["stage1"] = {"bit_acc": float(((dec["vit"].probs(e) > 0.5).float() == m).float().mean())}
            ims = {"cover": t, "pattern": 0.5 + 10 * (e - t), "encoded": e, "jpeg": jpeg(e, 30, differentiable=False),
                   "blur": gaussian_blur(e, 1.5), "crop": center_crop_resize(e, 0.6)}
        for n, v in ims.items():
            big = torch.nn.functional.interpolate(v.clamp(0, 1), size=(512, 512), mode="nearest")
            save(big[0].permute(1, 2, 0).cpu().numpy(), out / f"s1_{n}.png")

    if want("grid"):
        J["grid"] = {}
        for s in ctx.splits.test:
            data, clean = ctx.load_scene(s), load(ctx.clean_path(s))
            cam = data.cameras[data.heldout_idx[len(data.heldout_idx) // 2]]
            c = shoot(clean, cam, data.background)
            save(c, out / f"grid_{s}_clean.png")
            for d in DECS:
                for n, f in (("marked", "marked.pt"), ("attacked", "attacked_lam30.pt")):
                    if not (run(d, s) / f).exists():
                        continue
                    model = load(run(d, s) / f)
                    w = shoot(model, cam, data.background)
                    save(w, out / f"grid_{s}_{d}_{n}.png")
                    save(np.abs(w - c) * 10, out / f"grid_{s}_{d}_{n}_diff.png")
                    acc = bit_accuracy(decode_cameras(model, [cam], dec[d], ctx.device, data.background), msg(d, s))
                    J["grid"][f"{s}_{d}_{n}"] = {"psnr": psnr(w, c), "bit_acc": acc}

    if want("views"):
        data, marked = ctx.load_scene("lego"), load(run("vit", "lego") / "marked.pt")
        for k, i in enumerate((20, 130, 260)):
            save(shoot(marked, data.cameras[data.train_idx[i]], data.background), out / f"view{k + 1}.png")

    if want("heat"):
        for s in ("lego", "garden"):
            data, clean = ctx.load_scene(s), load(ctx.clean_path(s))
            cam = orbit(-50, 24, 3.6, 1200, 1000, 0.75) if s == "lego" else data.cameras[data.heldout_idx[len(data.heldout_idx) // 2]]
            marked, att = load(run("vit", s) / "marked.pt"), load(run("vit", s) / "attacked_lam30.pt")
            a, b = colour_change(marked, clean), colour_change(att, marked)
            top = torch.quantile(a[:: max(1, len(a) // 1_000_000)], 0.98)
            for n, v in (("mark", a), ("attack", b)):
                save(shoot(recolour(clean, (v / top).clamp(0, 1)), cam), out / f"heat_{s}_{n}.png")
            save(shoot(clean, cam, data.background if s != "lego" else (1, 1, 1)), out / f"heat_{s}_clean.png")

    if want("allviews"):
        Z = {}
        for s in ctx.splits.test:
            data = ctx.load_scene(s)
            clean = load(ctx.clean_path(s))
            Z[f"{s}/held"] = np.isin(np.arange(len(data.cameras)), data.heldout_idx)
            cam, crop, size = overview(data)
            base = clean
            if crop is not None:
                X = clean.params["means"].data
                r = (X - torch.tensor(crop[0], dtype=X.dtype, device=X.device)).norm(dim=1)
                big = clean.params["scales"].data.exp().max(1).values
                base = clean.subset((r < crop[1]) & (big < 0.1 * crop[1]))
            img = shoot(base, cam)
            for d in DECS:
                for n, f in (("marked", "marked.pt"), ("attacked", "attacked_lam30.pt")):
                    p = decode_cameras(load(run(d, s) / f), data.cameras, dec[d], ctx.device, data.background)
                    Z[f"{s}/{d}/{n}"] = p.numpy()
                    acc = ((p > 0.5).float() == msg(d, s)).float().mean(1).numpy()
                    Z[f"{s}/{d}/message"] = msg(d, s).numpy()
                    order = sorted(range(len(acc)), key=lambda i: -project(cam, data.cameras[i].center[None])[1][0])
                    step = 3 if len(acc) > 250 else 1
                    lines = [(seg, tuple(int(255 * v) for v in ACC(float(np.clip((acc[i] - 0.5) / 0.5, 0, 1)))[:3]),
                              3 if Z[f"{s}/held"][i] else 1.5)
                             for i in order if Z[f"{s}/held"][i] or i % step == 0 for seg in frustum(data.cameras[i], size)]
                    save(draw_lines(img, cam, lines), out / f"accmap_{s}_{d}_{n}.png")
        np.savez_compressed(out / "allviews.npz", **Z)

    if want("edits"):
        data, marked = ctx.load_scene("lego"), load(run("vit", "lego") / "marked.pt")
        cam = data.cameras[data.heldout_idx[len(data.heldout_idx) // 2]]
        with torch.no_grad():
            x = render(marked, [cam], background=data.background, clamp="hard").image
            for n, f in IMAGE_EDITS.items():
                save(f(x)[0].permute(1, 2, 0).cpu().numpy(), out / f"edit_{n}.png")
        save(x[0].permute(1, 2, 0).cpu().numpy(), out / "edit_none.png")
        for n, f in SCENE_EDITS.items():
            save(shoot(f(marked), cam, data.background), out / f"edit_{n}.png")

    if want("progress"):
        J["progress"] = {}
        a = ctx.cfg["attack"]
        for d, s in (("vit", "lego"), ("cnn", "lego")):
            data, clean, marked = ctx.load_scene(s), load(ctx.clean_path(s)), load(run(d, s) / "marked.pt")
            held = [data.cameras[i] for i in data.heldout_idx]
            cam, m, rows = held[len(held) // 2], msg(d, s), []
            c = shoot(clean, cam, data.background)
            for steps in (0, 10, 25, 50, 100, 200, 400, 700, 1000):
                if steps:
                    seed_everything(0)
                    att, info = whitebox_attack(marked, data, dec[d], WhiteBoxConfig.from_dict({**a, "lam_a": 30.0, "steps": steps}), ctx.device)
                else:
                    att = marked
                p = decode_cameras(att, held, dec[d], ctx.device, data.background)
                im, w = shoot(att, cam, data.background), shoot(marked, cam, data.background)
                rows.append({"steps": steps, "owner": bit_accuracy(p, m), "target": bit_accuracy(p, info["m_prime"]) if steps else None,
                             "psnr_vs_marked": psnr(im, w) if steps else None})
                if d == "vit":
                    save(im, out / f"prog_{steps}.png")
                    save(np.abs(im - w) * 10, out / f"prog_{steps}_diff.png")
            J["progress"][f"{d}/{s}"] = rows
            print(d, s, rows)

    js.write_text(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
