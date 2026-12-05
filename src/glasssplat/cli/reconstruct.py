"""``glasssplat reconstruct``: fit clean 3DGS models for validation/test scenes."""

from __future__ import annotations

import time

from glasssplat.cli.common import base_parser, make_context
from glasssplat.gaussians.reconstruct import ReconConfig, evaluate_views, reconstruct
from glasssplat.utils.device import synchronize
from glasssplat.utils.logging import RunLogger


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--scenes", nargs="*", help="default: validation + test scenes of the split")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    ctx = make_context(args)
    scenes = args.scenes or list(ctx.splits.validation + ctx.splits.test)
    rcfg = ReconConfig.from_dict(ctx.cfg.get("recon", {}))
    for scene in scenes:
        if ctx.clean_path(scene).exists() and not args.force:
            print(f"[reconstruct] {scene}: exists, skipping")
            continue
        data = ctx.load_scene(scene)
        log = RunLogger(ctx.scene_dir(scene), {"scene": scene, "recon": rcfg.__dict__})
        t0 = time.time()
        model = reconstruct(data, rcfg, ctx.device, log)
        synchronize(ctx.device)
        seconds = time.time() - t0
        model.save(ctx.clean_path(scene))
        metrics = {"scene": scene, "n_gaussians": len(model), "seconds": seconds,
                   "floats_per_gaussian": model.num_floats_per_gaussian(),
                   **{f"heldout_{k}": v for k, v in evaluate_views(model, data, data.heldout_idx).items()},
                   **{f"train_{k}": v for k, v in evaluate_views(model, data, data.train_idx[::7]).items()}}
        log.save_json("metrics.json", metrics)
        print(f"[reconstruct] {scene}: {metrics}")


if __name__ == "__main__":
    main()
