"""Gaussian figures for the report and slides, rendered from the trained scenes.

    python experiments/figures_render.py --config configs/final.yaml --out figures
"""

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from glasssplat.cli.common import base_parser, make_context
from glasssplat.camerapath.to_poses import load_step_stats
from glasssplat.data.cameras import camera_from_fov, look_at
from glasssplat.eval.camera_paths import PathSpec, path_cameras
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render
from glasssplat.utils.logging import read_json

BLUE, ORANGE, INK = (31, 95, 214), (217, 102, 10), (20, 23, 31)


def orbit(az, el, r, w, h, fov, target=(0, 0, 0), shift=(0, 0)):
    a, e, t = math.radians(az), math.radians(el), np.array(target, float)
    eye = t + r * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    c = camera_from_fov(look_at(eye, t, np.array([0, 0, 1.0])), fov, w, h)
    c.cx += shift[0]
    c.cy += shift[1]
    return c


@torch.no_grad()
def shoot(model, cam, bg=(1.0, 1.0, 1.0)):
    return render(model, [cam], background=bg, clamp="hard").image[0].permute(1, 2, 0).cpu().numpy()


def save(img, path):
    Image.fromarray((np.clip(img, 0, 1) * 255).round().astype("uint8")).save(path)


def centres(model, size, keep=1.0):
    """Every Gaussian replaced by a small opaque ball at its centre."""
    c = model.clone()
    p = c.params
    vis = torch.sigmoid(p["opacities"].data) > 0.2
    g = torch.Generator().manual_seed(0)
    mask = vis & (torch.rand(len(c), generator=g).to(vis.device) < keep)
    c = c.subset(mask)
    c.params["scales"].data[:] = math.log(size)
    c.params["opacities"].data[:] = 4.0
    return c


def ellipsoids(model, scale=0.5):
    """Gaussians shrunk and made opaque, so single ellipsoids show."""
    c = model.clone()
    o = c.params["opacities"].data
    c = c.subset(torch.sigmoid(o) > 0.2)
    c.params["scales"].data += math.log(scale)
    c.params["opacities"].data[:] = 5.0
    return c


def dissolve(model, cam, x0, x1, drift=0.9, dot=0.0035):
    """Scene intact right of pixel column x1, breaking into drifting Gaussians towards x0."""
    d = model.params["means"].device
    p = model.clone().params
    V = torch.tensor(cam.viewmat, dtype=torch.float32, device=d)
    X = p["means"].data
    Y = X @ V[:3, :3].T + V[:3, 3]
    s = 1 - ((cam.fx * Y[:, 0] / Y[:, 2] + cam.cx - x0) / (x1 - x0)).clamp(0, 1)
    g = torch.Generator().manual_seed(0)
    r, z = torch.rand(len(X), generator=g).to(d), torch.randn(len(X), 3, generator=g).to(d)
    k = ((s - 0.35 * r).clamp(0, 1) / 0.65).clamp(0, 1)
    p["means"].data = X + drift * (k ** 2.2)[:, None] * (-V[0, :3] * (0.25 + r[:, None] * 0.9) - V[1, :3] * 0.12 * z[:, :1] + 0.1 * z)
    w = (1.8 * k).clamp(0, 1)[:, None]
    p["scales"].data = p["scales"].data * (1 - w) + (math.log(dot) + 0.45 * z[:, :1]) * w
    o = p["opacities"].data
    p["opacities"].data = torch.where(k > 0, torch.maximum(o, 3 * w[:, 0] + o * (1 - w[:, 0])), o)
    # shortcut: thinning is tuned on ~100k Gaussians, rescaled so denser scenes show as many dots
    dens = min(1.0, 1e5 / len(X))
    keep = (r < 1 - (1 - 0.14 * dens) * k ** 0.6) & ((k <= 0) | (torch.sigmoid(o) > 0.2))
    return GaussianModel({a: b.data[keep] for a, b in p.items()}, model.sh_degree)


def project(cam, pts):
    Y = np.asarray(pts) @ cam.viewmat[:3, :3].T + cam.viewmat[:3, 3]
    uv = np.stack([cam.fx * Y[:, 0] / Y[:, 2] + cam.cx, cam.fy * Y[:, 1] / Y[:, 2] + cam.cy], 1)
    return uv, Y[:, 2]


def draw_lines(img, cam, lines, ss=2):
    """lines: (points (N,3), colour, width). Drawn over the render, supersampled."""
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8"))
    big = im.resize((im.width * ss, im.height * ss), Image.LANCZOS)
    d = ImageDraw.Draw(big)
    for pts, col, w in lines:
        uv, z = project(cam, pts)
        for a, b, za, zb in zip(uv[:-1], uv[1:], z[:-1], z[1:]):
            if za > 0.05 and zb > 0.05:
                d.line([tuple(a * ss), tuple(b * ss)], fill=col, width=int(w * ss))
    return np.asarray(big.resize(im.size, Image.LANCZOS)) / 255.0


def frustum(cam, size):
    x, y = size * cam.width / (2 * cam.fx), size * cam.height / (2 * cam.fy)
    c = np.array([[0, 0, 0], [-x, -y, size], [x, -y, size], [x, y, size], [-x, y, size]])
    P = c @ np.linalg.inv(cam.viewmat)[:3, :3].T + np.linalg.inv(cam.viewmat)[:3, 3]
    return P[[0, 1, 2, 3, 4, 1]], P[[2, 0, 3]], P[[0, 4]]


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--paths-json", default="outputs/camerapath/default/generated_paths.json")
    args = ap.parse_args()
    ctx = make_context(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    load = lambda p: GaussianModel.load(p, ctx.device)   # noqa: E731
    want = lambda n: not args.only or n in args.only     # noqa: E731
    run = lambda d, s: ctx.run_dir(d, s, 0, 0)           # noqa: E731

    if want("hero"):
        cam = orbit(-50, 24, 3.5, 1920, 1080, 1.02, (0, 0, 0.05), (330, 40))
        save(shoot(dissolve(load(ctx.clean_path("lego")), cam, 760, 1330), cam), out / "hero.png")
    if want("stages"):
        m = load(ctx.clean_path("lego"))
        cam = orbit(-50, 24, 3.6, 1200, 1000, 0.75, (0, 0, 0.0))
        for n, v in {"centres": centres(m, 0.0045, min(1, 25000 / len(m))), "ellipsoids": ellipsoids(m), "render": m}.items():
            save(shoot(v, cam), out / f"stage_{n}.png")
    if want("real_stages"):
        for s in ("garden", "room"):
            data, m = ctx.load_scene(s), load(ctx.clean_path(s))
            for k in (0, 1, 2, 3):
                cam = data.cameras[data.heldout_idx[k * len(data.heldout_idx) // 4]]
                for n, v in {"centres": centres(m, 0.004 * data.extent / 4, 0.35), "ellipsoids": ellipsoids(m, 0.6), "render": m}.items():
                    save(shoot(v, cam, data.background if n == "render" else (1, 1, 1)), out / f"{s}{k}_{n}.png")
    if want("rig"):
        data, m = ctx.load_scene("lego"), load(ctx.clean_path("lego"))
        cam = orbit(-58, 20, 13.5, 1400, 1080, 0.62, (0, 0, 1.3))
        held = set(int(i) for i in data.heldout_idx)
        order = sorted(range(len(data.cameras)), key=lambda i: -project(cam, data.cameras[i].center[None])[1][0])
        lines = [(seg, ORANGE if i in held else BLUE, 2 if i in held else 1) for i in order if i in held or i % 3 == 0
                 for seg in frustum(data.cameras[i], 0.28)]
        save(draw_lines(shoot(m, cam), cam, lines), out / "rig.png")
    if want("marks"):
        for s, dec in (("lego", "vit"), ("garden", "vit"), ("ship", "vit"), ("room", "vit")):
            if not (run(dec, s) / "marked.pt").exists():
                continue
            data = ctx.load_scene(s)
            cam = data.cameras[data.heldout_idx[len(data.heldout_idx) // 2]]
            c, w = (shoot(load(p), cam, data.background) for p in (ctx.clean_path(s), run(dec, s) / "marked.pt"))
            save(c, out / f"{s}_clean.png")
            save(w, out / f"{s}_marked.png")
            save(0.5 + 10 * (w - c), out / f"{s}_diff10.png")
            for lam in (0, 3, 30):
                f = run(dec, s) / f"attacked_lam{lam}.pt"
                if f.exists():
                    a = shoot(load(f), cam, data.background)
                    save(a, out / f"{s}_attacked{lam}.png")
                    save(0.5 + 10 * (a - c), out / f"{s}_attacked{lam}_diff10.png")
    if want("paths"):
        pj = read_json(Path(args.paths_json))
        pj["step_stats"] = load_step_stats(Path(args.paths_json).parent / pj["step_stats"]) if isinstance(pj["step_stats"], str) else pj["step_stats"]
        for s in ("lego", "garden"):
            if not ctx.clean_path(s).exists():
                continue
            data, m = ctx.load_scene(s), load(ctx.clean_path(s))
            paths = path_cameras(data, pj, PathSpec(**ctx.cfg.get("paths", {})))
            if s == "lego":
                cam = orbit(-58, 24, 12.5, 1400, 1080, 0.62, (0, 0, 1.2))
                lines = [(np.stack([c.center for c in p]), BLUE, 4) for p in paths]
                lines += [(seg, ORANGE, 1.5) for p in paths for seg in frustum(p[0], 0.25)]
                save(draw_lines(shoot(m, cam), cam, lines), out / "paths_lego.png")
            longest = sorted(range(len(paths)), key=lambda i: -len(paths[i]))[:6]
            for j, i in enumerate(longest):
                p = paths[i]
                for k in range(6):
                    save(shoot(m, p[round(k * (len(p) - 1) / 5)], data.background), out / f"film_{s}{j}_{k}.png")


if __name__ == "__main__":
    main()
