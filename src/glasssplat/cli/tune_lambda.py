"""``glasssplat tune-lambda``: pick the embedding fidelity weight lambda per decoder.

Proposal Sec. 4: lambda is tuned on the validation scenes so that embedding costs at most
``budget_db`` PSNR (vs ground truth) on held-out views. For every decoder we sweep a grid,
keep the lambdas that meet the budget, and choose the one with the lowest held-out BCE
(if none meets it, the one with the smallest drop). The choice is written to
``outputs/decoders/<name>/embed_lambda.json`` and used by ``glasssplat embed``.
"""

from __future__ import annotations

from glasssplat.cli.common import base_parser, make_context
from glasssplat.cli.embed import run_embedding
from glasssplat.utils.logging import write_json


def choose(results: list[dict], budget: float) -> dict:
    ok = [r for r in results if r["drop"] <= budget]
    return min(ok, key=lambda r: r["bce"]) if ok else min(results, key=lambda r: r["drop"])


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--decoders", nargs="*")
    ap.add_argument("--scenes", nargs="*", help="default: validation scenes")
    args = ap.parse_args(argv)
    ctx = make_context(args)
    t = ctx.cfg.get("tune_lambda", {})
    grid, budget = t.get("grid", [1, 3, 10, 30, 100]), t.get("budget_db", 0.5)
    for dec in args.decoders or ctx.cfg["experiments"]["decoders"]:
        results = []
        for lam in grid:
            per_scene = [run_embedding(ctx, dec, scene, 0, 0, {"lam": float(lam)}, tag=f"@lam{lam:g}", with_edits=False)
                         for scene in args.scenes or list(ctx.splits.validation)]
            results.append({"lam": float(lam),
                            "drop": sum(r["psnr_drop_vs_gt"] for r in per_scene) / len(per_scene),
                            "bce": sum(r["heldout"]["bce"] for r in per_scene) / len(per_scene),
                            "bit_acc": sum(r["heldout"]["bit_acc"] for r in per_scene) / len(per_scene)})
        best = choose(results, budget)
        write_json(ctx.decoder_dir(dec) / "embed_lambda.json", {**best, "budget_db": budget, "sweep": results})
        print(f"[tune-lambda] {dec}: lam={best['lam']:g} (drop {best['drop']:.2f} dB, BCE {best['bce']:.3f}, "
              f"BA {best['bit_acc']:.3f}); sweep={[(r['lam'], round(r['drop'], 2), round(r['bit_acc'], 3)) for r in results]}")


if __name__ == "__main__":
    main()
