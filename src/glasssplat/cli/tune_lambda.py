"""``glasssplat tune-lambda``: pick the embedding fidelity weight lambda per decoder.

Proposal Sec. 4: lambda is tuned on the validation scenes so that embedding stays within a
fidelity budget on held-out views. Two budgets (``tune_lambda.budget_ref``):

* ``gt``: PSNR drop vs ground truth <= ``budget_db`` (the proposal's wording). This does
  not transfer across scenes: the same change to the renders costs more dB on a scene that
  is already close to ground truth (hotdog, 39 dB clean: 0.63 dB; lego/ship, 32-34 dB:
  0.06-0.16 dB), so lambda tuned on hotdog left the test-scene marks needlessly weak.
* ``clean``: PSNR(marked, clean) >= ``min_psnr_vs_clean`` dB, which does not depend on how
  well the scene was reconstructed. 42 dB is the cost of a 0.5 dB drop vs ground truth on a
  typical 33 dB scene.

For every decoder we sweep a grid, keep the lambdas that meet the budget, and choose the one
with the lowest held-out BCE (if none meets it, the most faithful one). The choice is written
to ``outputs/decoders/<name>/embed_lambda.json`` and used by ``glasssplat embed``.
"""

from __future__ import annotations

from glasssplat.cli.common import base_parser, make_context
from glasssplat.cli.embed import run_embedding
from glasssplat.utils.logging import write_json


def choose(results: list[dict], budget: float, ref: str = "gt") -> dict:
    if ref == "clean":
        ok = [r for r in results if r["psnr_vs_clean"] >= budget]
        return min(ok, key=lambda r: r["bce"]) if ok else max(results, key=lambda r: r["psnr_vs_clean"])
    ok = [r for r in results if r["drop"] <= budget]
    return min(ok, key=lambda r: r["bce"]) if ok else min(results, key=lambda r: r["drop"])


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--decoders", nargs="*")
    ap.add_argument("--scenes", nargs="*", help="default: validation scenes")
    ap.add_argument("--lams", nargs="*", type=float,
                    help="only run these grid values and stop (lets several processes share the sweep; "
                         "a final call without --lams reuses their runs and picks lambda)")
    args = ap.parse_args(argv)
    ctx = make_context(args)
    t = ctx.cfg.get("tune_lambda", {})
    grid, ref = t.get("grid", [1, 3, 10, 30, 100]), t.get("budget_ref", "gt")
    budget = float(t["min_psnr_vs_clean"]) if ref == "clean" else float(t.get("budget_db", 0.5))
    for dec in args.decoders or ctx.cfg["experiments"]["decoders"]:
        if args.lams:
            for lam in args.lams:
                for scene in args.scenes or list(ctx.splits.validation):
                    run_embedding(ctx, dec, scene, 0, 0, {"lam": float(lam)}, tag=f"@lam{lam:g}", with_edits=False)
            continue
        results = []
        for lam in grid:
            per_scene = [run_embedding(ctx, dec, scene, 0, 0, {"lam": float(lam)}, tag=f"@lam{lam:g}", with_edits=False)
                         for scene in args.scenes or list(ctx.splits.validation)]
            results.append({"lam": float(lam),
                            "drop": sum(r["psnr_drop_vs_gt"] for r in per_scene) / len(per_scene),
                            "psnr_vs_clean": sum(r["embed_cost"]["psnr"] for r in per_scene) / len(per_scene),
                            "bce": sum(r["heldout"]["bce"] for r in per_scene) / len(per_scene),
                            "bit_acc": sum(r["heldout"]["bit_acc"] for r in per_scene) / len(per_scene)})
        best = choose(results, budget, ref)
        write_json(ctx.decoder_dir(dec) / "embed_lambda.json",
                   {**best, "budget_ref": ref, "budget": budget, "sweep": results})
        print(f"[tune-lambda] {dec}: lam={best['lam']:g} (drop {best['drop']:.2f} dB, "
              f"vs clean {best['psnr_vs_clean']:.1f} dB, BCE {best['bce']:.3f}, "
              f"BA {best['bit_acc']:.3f}); sweep={[(r['lam'], round(r['drop'], 2), round(r['bit_acc'], 3)) for r in results]}")


if __name__ == "__main__":
    main()
