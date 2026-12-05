"""``glasssplat paths``: verify watermarks along generated camera paths (proposal Sec. 6, link).

For each marked (and, if present, attacked) test scene, 20 GRU-generated camera paths
starting at held-out cameras are rendered; per-frame detection, path-level pooled
detection and object coverage are compared with the held-out capture cameras.
"""

from __future__ import annotations

from pathlib import Path

import torch

from glasssplat.camerapath.to_poses import load_step_stats
from glasssplat.cli.calibrate import load_calibration
from glasssplat.cli.common import Context, base_parser, make_context
from glasssplat.eval.camera_paths import PathSpec, path_cameras, path_lengths
from glasssplat.eval.verify import decode_cameras, summarise
from glasssplat.gaussians.model import GaussianModel
from glasssplat.gaussians.render import render
from glasssplat.metrics.detection import majority_vote
from glasssplat.utils.logging import read_json, write_json
from glasssplat.watermark.messages import run_message
from glasssplat.watermark.stage1 import load_decoder


@torch.no_grad()
def coverage(model: GaussianModel, cams, bg) -> float:
    return float(torch.cat([render(model, cams[i:i + 16], background=bg).alpha.mean((1, 2, 3)).cpu()
                            for i in range(0, len(cams), 16)]).mean())


def evaluate_paths(ctx: Context, decoder_name: str, scene: str, msg: int, seed: int, paths_json: dict,
                   spec: PathSpec) -> dict:
    run_dir = ctx.run_dir(decoder_name, scene, msg, seed)
    data = ctx.load_scene(scene)
    dec = load_decoder(ctx.decoder_path(decoder_name.split("@")[0]), ctx.device)
    taus = load_calibration(ctx, decoder_name.split("@")[0])["tau"]
    message = run_message(run_dir, msg)
    paths = path_cameras(data, paths_json, spec)
    flat = [c for p in paths for c in p]
    held = [data.cameras[i] for i in data.heldout_idx]
    models = {"marked": run_dir / "marked.pt"}
    models.update({p.stem: p for p in sorted(run_dir.glob("attacked_lam*.pt"))})
    res = {"decoder": decoder_name, "scene": scene, "n_paths": len(paths), "frames": len(flat),
           "path_length_mean": sum(path_lengths(paths)) / max(1, len(paths)), "spec": spec.__dict__, "models": {}}
    for name, path in models.items():
        model = GaussianModel.load(path, ctx.device)
        probs = decode_cameras(model, flat, dec, ctx.device, data.background)
        per_path, k = [], 0
        for p in paths:
            pr = probs[k:k + len(p)]; k += len(p)
            bits = majority_vote(pr, len(pr), num_groups=1)[0]
            per_path.append(int((bits == message).sum()) >= taus[16])
        res["models"][name] = {
            "path_frames": summarise(probs, message, taus, seed),
            "path_detect_rate": sum(per_path) / len(per_path),
            "heldout": summarise(decode_cameras(model, held, dec, ctx.device, data.background), message, taus, seed),
            "path_coverage": coverage(model, flat, data.background),
            "heldout_coverage": coverage(model, held, data.background),
        }
    write_json(run_dir / "paths_metrics.json", res)
    m = res["models"]["marked"]
    print(f"[paths] {decoder_name}/{scene}: frame BA {m['path_frames']['bit_acc']:.3f} vs held-out "
          f"{m['heldout']['bit_acc']:.3f}; path detection {m['path_detect_rate']:.2f}; coverage "
          f"{m['path_coverage']:.2f} vs {m['heldout_coverage']:.2f}")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--paths-json", default="outputs/camerapath/default/generated_paths.json")
    ap.add_argument("--decoders", nargs="*")
    ap.add_argument("--scenes", nargs="*")
    args = ap.parse_args(argv)
    ctx = make_context(args)
    spec = PathSpec(**ctx.cfg.get("paths", {}))
    paths_json = read_json(Path(args.paths_json))
    if isinstance(paths_json["step_stats"], str):
        paths_json["step_stats"] = load_step_stats(Path(args.paths_json).parent / paths_json["step_stats"])
    exp = ctx.cfg["experiments"]
    for dec in args.decoders or exp["decoders"]:
        for scene in args.scenes or list(ctx.splits.test):
            evaluate_paths(ctx, dec, scene, exp["messages"][0], exp["seeds"][0], paths_json, spec)


if __name__ == "__main__":
    main()
