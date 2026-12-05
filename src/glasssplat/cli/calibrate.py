"""``glasssplat calibrate``: null set and detection thresholds for each decoder.

Unmarked (clean) test scenes are rendered from random poses, decoded, and scored
against many random owner messages. tau_n is the smallest threshold with empirical
FPR <= target for n-view majority pooling (and never below the Bin(32, 1/2) value).
Half of the null scores are held back to check the realised FPR (a sanity check).
"""

from __future__ import annotations

import numpy as np
import torch

from glasssplat.cli.common import base_parser, make_context
from glasssplat.eval.poses import random_sphere_poses
from glasssplat.eval.verify import POOL_SIZES, decode_cameras, null_scores
from glasssplat.gaussians.model import GaussianModel
from glasssplat.metrics.detection import binomial_threshold, calibrate_threshold, tpr_at_threshold
from glasssplat.utils.logging import write_json
from glasssplat.watermark.stage1 import load_decoder


def null_probs_for(ctx, decoder_name: str, scenes: list[str], n_poses: int) -> torch.Tensor:
    dec = load_decoder(ctx.decoder_path(decoder_name), ctx.device)
    out = []
    for i, scene in enumerate(scenes):
        data = ctx.load_scene(scene)
        clean = GaussianModel.load(ctx.clean_path(scene), ctx.device)
        cams = random_sphere_poses(data.cameras[0], n_poses, data.extent, seed=1000 + i)
        out.append(decode_cameras(clean, cams, dec, ctx.device, data.background))
    return torch.cat(out)


def calibrate(ctx, decoder_name: str, scenes: list[str]) -> dict:
    e = ctx.cfg["eval"]
    probs = null_probs_for(ctx, decoder_name, scenes, e["null_poses"])
    perm = torch.randperm(probs.shape[0], generator=torch.Generator().manual_seed(0))
    cal, chk = probs[perm[::2]], probs[perm[1::2]]
    L = probs.shape[1]
    res = {"decoder": decoder_name, "scenes": scenes, "null_renders": int(probs.shape[0]),
           "fpr_target": e["fpr"], "binomial_tau": binomial_threshold(L, e["fpr"]), "tau": {}, "check_fpr": {},
           "null_scores_count": {}}
    for n in POOL_SIZES:
        s_cal = null_scores(cal, n, e["null_messages"], seed=n, pool_groups=e["pool_groups"])
        s_chk = null_scores(chk, n, e["null_messages"], seed=100 + n, pool_groups=e["pool_groups"])
        tau = calibrate_threshold(s_cal, L, e["fpr"])
        res["tau"][n] = tau
        res["check_fpr"][n] = tpr_at_threshold(s_chk, tau)
        res["null_scores_count"][n] = int(len(s_cal))
        if n == 1:
            res["null_hist_n1"] = np.bincount(np.concatenate([s_cal, s_chk]).astype(int), minlength=L + 1).tolist()
    ctx.null_dir(decoder_name).mkdir(parents=True, exist_ok=True)
    torch.save(probs, ctx.null_dir(decoder_name) / "null_probs.pt")
    write_json(ctx.null_dir(decoder_name) / "calibration.json", res)
    return res


def load_calibration(ctx, decoder_name: str) -> dict:
    from glasssplat.utils.logging import read_json
    res = read_json(ctx.null_dir(decoder_name) / "calibration.json")
    res["tau"] = {int(k): v for k, v in res["tau"].items()}
    return res


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--decoders", nargs="*")
    ap.add_argument("--scenes", nargs="*", help="unmarked scenes for the null set (default: test scenes)")
    args = ap.parse_args(argv)
    ctx = make_context(args)
    scenes = args.scenes or list(ctx.splits.test)
    for name in args.decoders or ctx.cfg["experiments"]["decoders"]:
        res = calibrate(ctx, name, scenes)
        print(f"[calibrate] {name}: tau={res['tau']} check_fpr={res['check_fpr']} renders={res['null_renders']}")


if __name__ == "__main__":
    main()
