"""``glasssplat embed``: Stage-2 embedding plus clean-decoding and l1-robustness evaluation.

For every (decoder, scene, message, seed) this writes ``marked.pt`` and
``metrics.json`` into ``outputs/runs/<decoder>/<scene>/m<msg>_s<seed>/``:

* embedding cost: PSNR/SSIM of marked vs clean renders on held-out views,
* decoding on held-out views: BCE, bit accuracy, TPR at n = 1, 4, 16,
* unmarked scene (sanity: BCE ~ ln 2, accuracy ~ 0.5, TPR ~ FPR),
* l1 image edits and l1 scene edits,
* per-view probabilities for the error analysis (``heldout_probs.pt``).
"""

from __future__ import annotations

import time

import numpy as np
import torch

from glasssplat.attacks.image_edits import IMAGE_EDITS
from glasssplat.attacks.scene_edits import SCENE_EDITS
from glasssplat.cli.calibrate import load_calibration
from glasssplat.cli.common import Context, base_parser, make_context
from glasssplat.eval.poses import distance_to_nearest
from glasssplat.eval.verify import decode_cameras, summarise
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render_many
from glasssplat.metrics.bits import per_bit_accuracy
from glasssplat.metrics.image import psnr, ssim
from glasssplat.utils.config import deep_merge
from glasssplat.utils.logging import RunLogger
from glasssplat.utils.seed import seed_everything
from glasssplat.watermark.embed import EmbedConfig, embed_message
from glasssplat.watermark.decoders.guardsplat import GuardSplatDecoder
from glasssplat.watermark.guardsplat_embed import GuardSplatEmbedConfig, guardsplat_embed
from glasssplat.watermark.messages import owner_message, to_str
from glasssplat.watermark.stage1 import load_decoder


def quality(model_a: GaussianModel, ref: torch.Tensor, cams, bg) -> dict[str, float]:
    pred = render_many(model_a, cams, background=bg)
    return {"psnr": float(psnr(pred, ref).mean()), "ssim": float(ssim(pred, ref))}


def tuned_lambda(ctx: Context, decoder_name: str) -> float | None:
    f = ctx.decoder_dir(decoder_name) / "embed_lambda.json"
    if f.exists():
        from glasssplat.utils.logging import read_json
        return float(read_json(f)["lam"])
    return None


def run_embedding(ctx: Context, decoder_name: str, scene: str, msg: int, seed: int,
                  embed_overrides: dict | None = None, tag: str = "", force: bool = False,
                  with_edits: bool = True) -> dict:
    run_dir = ctx.run_dir(decoder_name + tag, scene, msg, seed)
    if (run_dir / "metrics.json").exists() and not force:
        print(f"[embed] {run_dir}: exists, skipping")
        from glasssplat.utils.logging import read_json
        return read_json(run_dir / "metrics.json")
    seed_everything(seed)
    data = ctx.load_scene(scene)
    clean = GaussianModel.load(ctx.clean_path(scene), ctx.device)
    dec = load_decoder(ctx.decoder_path(decoder_name), ctx.device)
    message = owner_message(ctx.decoder_dir(decoder_name), msg)
    if isinstance(dec, GuardSplatDecoder):
        ecfg = GuardSplatEmbedConfig.from_dict({**ctx.cfg.get("guardsplat_embed", {}), **(embed_overrides or {}),
                                                "seed": seed})
        log = RunLogger(run_dir, {"decoder": decoder_name, "scene": scene, "message": to_str(message), "seed": seed,
                                  "embed": ecfg.__dict__, "embed_source": "port"})
        t0 = time.time()
        marked = guardsplat_embed(clean, data, dec, message, ecfg, ctx.device, log)
    else:
        base = dict(ctx.cfg.get("embed", {}))
        lam = tuned_lambda(ctx, decoder_name)
        if lam is not None:
            base["lam"] = lam
        elif ctx.cfg.get("tune_lambda", {}).get("required", False) and "lam" not in (embed_overrides or {}):
            raise SystemExit(f"[embed] no tuned lambda for {decoder_name}: run `glasssplat tune-lambda` first")
        ecfg = EmbedConfig.from_dict({**deep_merge(base, embed_overrides or {}), "seed": seed})
        log = RunLogger(run_dir, {"decoder": decoder_name, "scene": scene, "message": to_str(message), "seed": seed,
                                  "embed": ecfg.__dict__})
        t0 = time.time()
        marked = embed_message(clean, data, dec, message, ecfg, ctx.device, log)
    embed_seconds = time.time() - t0
    return evaluate_marked(ctx, decoder_name + tag, scene, msg, seed, marked, message, dec, run_dir,
                           {"embed_seconds": embed_seconds, "embed_cfg": ecfg.__dict__}, with_edits)


def evaluate_marked(ctx: Context, run_name: str, scene: str, msg: int, seed: int, marked: GaussianModel,
                    message: torch.Tensor, dec, run_dir, extra: dict, with_edits: bool = True) -> dict:
    decoder_name = run_name.split("@")[0]
    data = ctx.load_scene(scene)
    clean = GaussianModel.load(ctx.clean_path(scene), ctx.device)
    taus = load_calibration(ctx, decoder_name)["tau"]
    cfg = None if (run_dir / "config.yaml").exists() else {"run": run_name, "scene": scene,
                                                            "message": to_str(message), "seed": seed, **extra}
    log = RunLogger(run_dir, cfg)
    marked.save(run_dir / "marked.pt")
    torch.save(message.cpu(), run_dir / "message.pt")

    held = [data.cameras[i] for i in data.heldout_idx]
    train_cams = [data.cameras[i] for i in data.train_idx]
    bg = data.background
    gt_held = torch.from_numpy(data.images[data.heldout_idx]).permute(0, 3, 1, 2)
    clean_held = render_many(clean, held, background=bg)

    res: dict = {"decoder": run_name, "scene": scene, "message_id": msg, "seed": seed, "tau": taus, **extra}
    res["embed_cost"] = quality(marked, clean_held, held, bg)
    res["marked_vs_gt"] = quality(marked, gt_held, held, bg)
    res["clean_vs_gt"] = quality(clean, gt_held, held, bg)

    probs_held = decode_cameras(marked, held, dec, ctx.device, bg)
    probs_train = decode_cameras(marked, train_cams[::4], dec, ctx.device, bg)
    res["heldout"] = summarise(probs_held, message, taus, seed)
    res["train_views"] = summarise(probs_train, message, taus, seed)
    res["unmarked"] = summarise(decode_cameras(clean, held, dec, ctx.device, bg), message, taus, seed)

    res["psnr_drop_vs_gt"] = res["clean_vs_gt"]["psnr"] - res["marked_vs_gt"]["psnr"]
    if not with_edits:
        log.save_json("metrics.json", res)
        print(f"[embed] {run_name}/{scene}: drop {res['psnr_drop_vs_gt']:.2f} dB, "
              f"held-out BA {res['heldout']['bit_acc']:.3f} BCE {res['heldout']['bce']:.3f}")
        return res
    res["image_edits"] = {name: summarise(decode_cameras(marked, held, dec, ctx.device, bg, edit=f), message, taus, seed)
                          for name, f in IMAGE_EDITS.items()}
    res["scene_edits"] = {}
    for name, f in SCENE_EDITS.items():
        edited = f(marked)
        s = summarise(decode_cameras(edited, held, dec, ctx.device, bg), message, taus, seed)
        s["psnr_vs_gt"] = quality(edited, gt_held, held, bg)["psnr"]
        res["scene_edits"][name] = s

    dist = distance_to_nearest(held, train_cams)
    torch.save({"probs": probs_held, "message": message, "dist_to_train": torch.from_numpy(dist),
                "heldout_idx": data.heldout_idx}, run_dir / "heldout_probs.pt")
    res["per_bit_acc_heldout"] = per_bit_accuracy(probs_held, message).tolist()
    log.save_json("metrics.json", res)
    print(f"[embed] {run_name}/{scene}/m{msg}_s{seed}: cost PSNR {res['embed_cost']['psnr']:.2f} dB, "
          f"held-out BA {res['heldout']['bit_acc']:.3f} BCE {res['heldout']['bce']:.3f} "
          f"TPR@1 {res['heldout'].get('tpr@n1', float('nan')):.2f}")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--decoders", nargs="*")
    ap.add_argument("--scenes", nargs="*", help="default: test scenes")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="", help="run-name suffix, e.g. @port (runs go to outputs/runs/<decoder><tag>/)")
    args = ap.parse_args(argv)
    ctx = make_context(args)
    exp = ctx.cfg["experiments"]
    for dec in args.decoders or exp["decoders"]:
        for scene in args.scenes or list(ctx.splits.test):
            for msg in exp["messages"]:
                for seed in exp["seeds"]:
                    run_embedding(ctx, dec, scene, msg, seed, tag=args.tag, force=args.force)


if __name__ == "__main__":
    main()
