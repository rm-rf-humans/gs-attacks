"""Extra analyses for the report (message 0, seed 0). Writes <out_root>/extras/<study>_<decoder>_<scene>.json.

* density:  embed with every k-th embedding camera only, so the gap between embedding and held-out
            cameras grows while scene, decoder and lambda stay the same.
* budget:   white-box attack that only uses k cameras of the scene.

    python experiments/extras.py --config configs/final.yaml --study density --decoders vit --scenes lego
"""

import copy

import numpy as np
import torch

from glasssplat.attacks.whitebox import WhiteBoxConfig, whitebox_attack
from glasssplat.cli.calibrate import load_calibration
from glasssplat.cli.common import base_parser, make_context
from glasssplat.cli.embed import tuned_lambda
from glasssplat.eval.poses import distance_to_nearest
from glasssplat.eval.verify import decode_cameras, summarise
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render_many
from glasssplat.metrics.bits import bit_accuracy
from glasssplat.metrics.image import psnr
from glasssplat.utils.logging import write_json
from glasssplat.utils.seed import seed_everything
from glasssplat.watermark.embed import EmbedConfig, embed_message
from glasssplat.watermark.stage1 import load_decoder


def with_views(data, idx):
    """The same scene with only ``idx`` as embedding / attack cameras."""
    cls = type("FewViews", (type(data),), {"train_idx": property(lambda self: idx)})
    d = copy.copy(data)
    d.__class__ = cls
    return d


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--study", choices=["density", "budget"], required=True)
    ap.add_argument("--decoders", nargs="*", default=["cnn", "vit"])
    ap.add_argument("--scenes", nargs="*", default=["lego", "ship"])
    args = ap.parse_args()
    ctx = make_context(args)
    out = ctx.out / "extras"
    out.mkdir(parents=True, exist_ok=True)
    for name in args.decoders:
        dec, taus = load_decoder(ctx.decoder_path(name), ctx.device), load_calibration(ctx, name)["tau"]
        for scene in args.scenes:
            f = out / f"{args.study}_{name}_{scene}.json"
            if f.exists():
                continue
            data = ctx.load_scene(scene)
            run = ctx.run_dir(name, scene, 0, 0)
            msg = torch.load(run / "message.pt", weights_only=True)
            clean, marked = (GaussianModel.load(p, ctx.device) for p in (ctx.clean_path(scene), run / "marked.pt"))
            held, full, bg = [data.cameras[i] for i in data.heldout_idx], data.train_idx, data.background
            ref = render_many(clean, held, background=bg)
            rows = []

            def record(model, cams, **kw):
                p = decode_cameras(model, held, dec, ctx.device, bg)
                r = {**kw, "heldout": summarise(p, msg, taus, 0), "seen": bit_accuracy(decode_cameras(model, cams, dec, ctx.device, bg), msg),
                     "psnr_vs_clean": float(psnr(render_many(model, held, background=bg), ref).mean())}
                rows.append(r)
                print(args.study, name, scene, kw, round(r["heldout"]["bit_acc"], 3), round(r["seen"], 3), round(r["psnr_vs_clean"], 1), flush=True)

            if args.study == "density":
                for k in (1, 2, 4, 8, 16, 32):
                    idx = full[::k]
                    seed_everything(0)
                    cfg = EmbedConfig.from_dict({**ctx.cfg["embed"], "lam": tuned_lambda(ctx, name), "seed": 0})
                    cfg.views_per_step = min(cfg.views_per_step, len(idx))
                    m = embed_message(clean, with_views(data, idx), dec, msg, cfg, ctx.device)
                    cams = [data.cameras[i] for i in idx]
                    record(m, cams, views=len(idx), distance=float(np.median(distance_to_nearest(held, cams)) / data.extent))
            else:
                for k in (1, 4, 16, 64, len(full)):
                    idx = [full[i] for i in np.linspace(0, len(full) - 1, k).round().astype(int)]
                    seed_everything(0)
                    cfg = WhiteBoxConfig.from_dict({**ctx.cfg["attack"], "lam_a": 30.0, "views_per_step": min(8, k)})
                    m, _ = whitebox_attack(marked, with_views(data, idx), dec, cfg, ctx.device)
                    record(m, [data.cameras[i] for i in idx], views=k)
            write_json(f, rows)


if __name__ == "__main__":
    main()
