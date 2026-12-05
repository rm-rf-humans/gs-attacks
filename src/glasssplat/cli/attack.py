"""``glasssplat attack``: the l3 white-box removal study (proposal Sec. 5).

For each marked scene and each lambda_a, the attacker optimises the scene towards a
random message on training views. We report, on held-out views:

* PSNR drop against ground truth (the attacker's quality cost),
* bit accuracy on training vs held-out views (view gap Delta_view),
* TPR at n = 1, 4, 16 and whether the pooled ownership test fails (removal),
* Jensen-Shannon divergence between matching-bit histograms (random poses) of the
  attacked scene and of the null set,
* attack cost relative to reconstructing the scene from photos.
"""

from __future__ import annotations

import time

import torch

from glasssplat.attacks.whitebox import WhiteBoxConfig, whitebox_attack
from glasssplat.cli.calibrate import load_calibration
from glasssplat.cli.common import Context, base_parser, make_context
from glasssplat.eval.poses import random_eval_poses
from glasssplat.eval.verify import decode_cameras, summarise
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render_many
from glasssplat.metrics.bits import matching_bits
from glasssplat.metrics.detection import majority_vote
from glasssplat.metrics.divergence import js_divergence, score_histogram
from glasssplat.metrics.image import psnr
from glasssplat.utils.logging import RunLogger, read_json
from glasssplat.utils.seed import seed_everything
from glasssplat.watermark.messages import run_message
from glasssplat.watermark.stage1 import load_decoder


def pooled_all_views_detected(probs: torch.Tensor, message: torch.Tensor, tau16: int) -> bool:
    bits = majority_vote(probs, probs.shape[0], num_groups=1)[0]
    return int((bits == message).sum()) >= tau16


def run_attack(ctx: Context, decoder_name: str, scene: str, msg: int, seed: int, force: bool = False) -> dict:
    run_dir = ctx.run_dir(decoder_name, scene, msg, seed)
    out_path = run_dir / "attack_metrics.json"
    if out_path.exists() and not force:
        print(f"[attack] {run_dir}: exists, skipping")
        return read_json(out_path)
    seed_everything(seed)
    a = ctx.cfg["attack"]
    e = ctx.cfg["eval"]
    data = ctx.load_scene(scene)
    marked = GaussianModel.load(run_dir / "marked.pt", ctx.device)
    dec = load_decoder(ctx.decoder_path(decoder_name.split("@")[0]), ctx.device)
    cal = load_calibration(ctx, decoder_name.split("@")[0])
    taus = cal["tau"]
    message = run_message(run_dir, msg)
    recon_seconds = read_json(ctx.scene_dir(scene) / "metrics.json")["seconds"]
    null_hist = torch.tensor(cal["null_hist_n1"], dtype=torch.float64).numpy()

    held = [data.cameras[i] for i in data.heldout_idx]
    train_cams = [data.cameras[i] for i in data.train_idx]
    rand_cams = random_eval_poses(data, e["random_eval_poses"], seed=777)
    gt_held = torch.from_numpy(data.images[data.heldout_idx]).permute(0, 3, 1, 2)
    bg = data.background
    marked_psnr = float(psnr(render_many(marked, held, background=bg), gt_held).mean())
    marked_detected = pooled_all_views_detected(decode_cameras(marked, held, dec, ctx.device, bg), message, taus[16])

    log = RunLogger(run_dir / "attack", {"attack": a, "decoder": decoder_name, "scene": scene})
    results = {"decoder": decoder_name, "scene": scene, "message_id": msg, "seed": seed,
               "marked_psnr_vs_gt": marked_psnr,
               "marked_detected_pooled_all": marked_detected, "recon_seconds": recon_seconds, "levels": []}
    for lam in a["lam_a"]:
        cfg = WhiteBoxConfig.from_dict({**a, "lam_a": float(lam), "seed": seed})
        t0 = time.time()
        attacked, info = whitebox_attack(marked, data, dec, cfg, ctx.device, log)
        secs = time.time() - t0
        attacked.save(run_dir / f"attacked_lam{lam:g}.pt")
        probs_held = decode_cameras(attacked, held, dec, ctx.device, bg)
        probs_train = decode_cameras(attacked, train_cams[::4], dec, ctx.device, bg)
        probs_rand = decode_cameras(attacked, rand_cams, dec, ctx.device, bg)
        att_psnr = float(psnr(render_many(attacked, held, background=bg), gt_held).mean())
        held_s, train_s = summarise(probs_held, message, taus, seed), summarise(probs_train, message, taus, seed)
        hist = score_histogram(matching_bits(probs_rand, message).numpy())
        level = {
            "lam_a": float(lam), "attack_seconds": secs, "cost_ratio": secs / recon_seconds,
            "psnr_vs_gt": att_psnr, "psnr_drop": marked_psnr - att_psnr,
            "heldout": held_s, "train_views": train_s,
            "view_gap": train_s["bit_acc"] - held_s["bit_acc"],
            "read_message_correct": float((info["m_hat"] == message).float().mean()),
            "target_bit_acc_heldout": float(((probs_held > 0.5).float() == info["m_prime"]).float().mean()),
            "target_bit_acc_train": float(((probs_train > 0.5).float() == info["m_prime"]).float().mean()),
            "target_agreement_with_m": float((info["m_prime"] == message).float().mean()),
            "detected_pooled_all": pooled_all_views_detected(probs_held, message, taus[16]),
            "js_to_null": js_divergence(hist + 1e-9, null_hist + 1e-9),
            "random_pose_bit_acc": summarise(probs_rand, message, taus, seed)["bit_acc"],
        }
        level["removed"] = marked_detected and not level["detected_pooled_all"]   # only a detectable mark can be removed
        results["levels"].append(level)
        print(f"[attack] {decoder_name}/{scene} lam_a={lam:g}: PSNR drop {level['psnr_drop']:.2f} dB, "
              f"BA held {held_s['bit_acc']:.3f} train {train_s['bit_acc']:.3f}, removed={level['removed']}")
    log.save_json("../attack_metrics.json", results)
    return results


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--decoders", nargs="*")
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    ctx = make_context(args)
    exp = ctx.cfg["experiments"]
    for dec in args.decoders or exp["decoders"]:
        for scene in args.scenes or list(ctx.splits.test):
            for msg in exp["messages"][:1]:
                for seed in exp["seeds"]:
                    if not (ctx.run_dir(dec, scene, msg, seed) / "marked.pt").exists():
                        print(f"[attack] {dec}/{scene}/m{msg}_s{seed}: no marked scene, skipping")
                        continue   # e.g. the official GuardSplat code made one run per scene
                    run_attack(ctx, dec, scene, msg, seed, force=args.force)


if __name__ == "__main__":
    main()
