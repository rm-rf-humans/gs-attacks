"""``glasssplat ablate``: representation-design ablations (proposal Sec. 4.2).

One factor at a time, on the validation scene(s), for one decoder:
which parameters carry the mark (colour vs all), distortion layer (on vs off),
and views per embedding step (1 vs 4).
"""

from __future__ import annotations

from glasssplat.cli.common import base_parser, make_context
from glasssplat.cli.embed import run_embedding

ABLATIONS: dict[str, dict] = {
    "base": {},
    "params_all": {"params": "all"},
    "no_distortion": {"distortion": False},
    "views1": {"views_per_step": 1},
    "jit3": {"pose_jitter_deg": 3.0, "pose_jitter_shift": 0.02},
    "jit6": {"pose_jitter_deg": 6.0, "pose_jitter_shift": 0.05},
    "jit10": {"pose_jitter_deg": 10.0, "pose_jitter_shift": 0.1},
    "shift4": {"shift_eot_px": 4.0},
    "shift16": {"shift_eot_px": 16.0},
}


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--decoder", default="cnn")
    ap.add_argument("--scenes", nargs="*", help="default: validation scenes")
    ap.add_argument("--only", nargs="*", choices=sorted(ABLATIONS))
    args = ap.parse_args(argv)
    ctx = make_context(args)
    default = [n for n in ABLATIONS if not n.startswith(("jit", "shift"))]
    for scene in args.scenes or list(ctx.splits.validation):
        for name in args.only or default:
            run_embedding(ctx, args.decoder, scene, 0, 0, ABLATIONS[name], tag=f"@ablate-{name}")


if __name__ == "__main__":
    main()
