"""``glasssplat report``: collect every metrics JSON into Markdown tables, sanity checks and figures."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from glasssplat.cli.common import Context, base_parser, make_context
from glasssplat.utils.logging import read_json


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(_fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def mean_std(xs: list[float]) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    return f"{np.mean(xs):.3f}" if len(xs) == 1 else f"{np.mean(xs):.3f} ± {np.std(xs):.3f}"


class Report:
    def __init__(self, ctx: Context, fig_rel: str = "figures"):
        self.ctx, self.parts, self.checks, self.fig_rel = ctx, [], [], fig_rel

    def h(self, text: str, level: int = 2) -> None:
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text: str) -> None:
        self.parts.append(text + "\n")

    def check(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append((name, ok, detail))

    def _decoder_names(self) -> list[str]:
        order = list(self.ctx.cfg["experiments"]["decoders"])
        found = sorted(p.parent.name for p in (self.ctx.out / "decoders").glob("*/metrics.json"))
        return order + [n for n in found if n not in order]

    def reconstruction(self) -> None:
        rows = []
        for d in sorted((self.ctx.out / "scenes").glob("*/metrics.json")):
            m = read_json(d)
            rows.append([m["scene"], m["n_gaussians"], m["floats_per_gaussian"], m["heldout_psnr"], m["heldout_ssim"],
                         m["train_psnr"], round(m["seconds"]) if math.isfinite(m["seconds"]) else "–"])
        self.h("1. Clean 3DGS reconstructions (held-out = every 8th camera)")
        self.p(table(["scene", "#Gaussians", "floats/G", "held-out PSNR", "held-out SSIM", "train PSNR", "time (s)"], rows))

    def decoders(self) -> None:
        rows = []
        for name in self._decoder_names():
            f = self.ctx.decoder_dir(name) / "metrics.json"
            if not f.exists():
                continue
            m = read_json(f)
            if "clean_bce" not in m:
                continue
            rows.append([name, m["params"], m["clean_bce"], m["clean_bit_acc"], m["clean_psnr"],
                         m["distorted_bce"], m["distorted_bit_acc"], m["clean_null_bit_acc"], round(m["seconds"])])
            self.check(f"{name}: unmarked crops decode at chance", abs(m["clean_null_bit_acc"] - 0.5) < 0.03,
                       f"null bit acc {m['clean_null_bit_acc']:.3f}")
        self.h("2. Stage 1: encoder-decoder training (validation-scene crops, 128x128)")
        self.p(table(["decoder", "params", "BCE", "bit acc", "encoded PSNR", "BCE (distorted)",
                      "bit acc (distorted)", "null bit acc", "time (s)"], rows))

    def calibration(self) -> None:
        rows = []
        for name in self._decoder_names():
            f = self.ctx.null_dir(name) / "calibration.json"
            if not f.exists():
                continue
            c = read_json(f)
            rows.append([name, c["null_renders"], c["binomial_tau"]] + [c["tau"][str(n)] for n in (1, 4, 16)]
                        + [c["check_fpr"][str(n)] for n in (1, 4, 16)])
            worst = max(c["check_fpr"].values())
            self.check(f"{name}: held-back null FPR <= 2x target", worst <= 2 * c["fpr_target"],
                       f"max check FPR {worst:.2e} (target {c['fpr_target']:.0e})")
        self.h("3. Detection thresholds from the null set (unmarked test scenes, random poses)")
        self.p(table(["decoder", "null renders", "Bin(32,½) τ", "τ n=1", "τ n=4", "τ n=16",
                      "FPR check n=1", "n=4", "n=16"], rows))

    def _runs(self, pattern: str = "*") -> list[dict]:
        out = []
        for f in sorted((self.ctx.out / "runs").glob(f"{pattern}/*/*/metrics.json")):
            out.append(read_json(f))
        return out

    @staticmethod
    def is_main_run(name: str) -> bool:
        tag = name.partition("@")[2]
        return not tag.startswith(("lam", "ablate-"))

    def main_table(self) -> None:
        runs = [r for r in self._runs() if self.is_main_run(r["decoder"])]
        rows = []
        lam_rows = []
        for name in self._decoder_names():
            f = self.ctx.decoder_dir(name) / "embed_lambda.json"
            if f.exists():
                t = read_json(f)
                lam_rows += [[name, r["lam"], r["drop"], r.get("psnr_vs_clean", float("nan")), r["bce"], r["bit_acc"],
                              r["lam"] == t["lam"]] for r in t["sweep"]]
                ref = t.get("budget_ref", "gt")
                budget = t.get("budget", t.get("budget_db"))
        if lam_rows:
            what = (f"PSNR of marked vs clean renders >= {budget:g} dB" if ref == "clean"
                    else f"embedding costs <= {budget:g} dB vs ground truth")
            self.h(f"3b. Tuning lambda on the validation scene (budget: {what})")
            self.p(table(["decoder", "λ", "PSNR drop vs GT", "PSNR vs clean", "held-out BCE", "held-out bit acc",
                          "chosen"], lam_rows))
        by_dec = defaultdict(list)
        for r in runs:
            by_dec[r["decoder"]].append(r)
            h = r["heldout"]
            rows.append([r["decoder"], r["scene"], r.get("psnr_drop_vs_gt"), r["embed_cost"]["psnr"],
                         r["heldout"]["bce"], h["bit_acc"],
                         h.get("tpr@n1"), h.get("tpr@n4"), h.get("tpr@n16"), r["train_views"]["bit_acc"],
                         r["unmarked"]["bce"], r["unmarked"]["bit_acc"], r["unmarked"].get("tpr@n1")])
            self.check(f"{r['decoder']}/{r['scene']}: beats ln2 on marked held-out views",
                       h["bce"] < math.log(2), f"BCE {h['bce']:.3f}")
            self.check(f"{r['decoder']}/{r['scene']}: unmarked scene not detected (n=1)",
                       r["unmarked"].get("tpr@n1", 0) <= 0.05, f"TPR {r['unmarked'].get('tpr@n1', 0):.3f}")
        self.h("4. Decoding on held-out views of marked test scenes (Q1)")
        self.p("Embedding cost is the PSNR drop vs ground truth on held-out views. BCE is the primary metric (lower is better); "
               "TPR at FPR 1e-3 with n-view majority pooling.\n")
        self.p(table(["decoder", "scene", "PSNR drop vs GT (dB)", "PSNR vs clean (dB)", "BCE", "bit acc", "TPR n=1", "TPR n=4", "TPR n=16",
                      "bit acc (train views)", "unmarked BCE", "unmarked bit acc", "unmarked TPR n=1"], rows))
        summ = [[d, mean_std([r.get("psnr_drop_vs_gt") for r in rs]), mean_std([r["heldout"]["bce"] for r in rs]),
                 mean_std([r["heldout"]["bit_acc"] for r in rs]), mean_std([r["heldout"].get("tpr@n16") for r in rs])]
                for d, rs in by_dec.items()]
        self.p("\nMean over test scenes (± std where more than one run):\n")
        self.p(table(["decoder", "PSNR drop (dB)", "BCE", "bit acc", "TPR n=16"], summ))

    def guardsplat(self) -> None:
        runs = [r for r in self._runs("guardsplat*") if self.is_main_run(r["decoder"])]
        if not runs:
            return
        self.h("4b. GuardSplat (CVPR 2025): official embedding vs our port")
        self.p("`guardsplat` on lego/ship = SH offsets learned by the official run_watermark.py and imported; "
               "elsewhere and for `guardsplat@port` = our port of its embedding (same losses and defaults, "
               "training cameras of the scene). Official-camera bit acc = GuardSplat's own 200 test poses "
               "rendered with our renderer (should match the official evaluation log).\n")
        rows = [[r["decoder"], r["scene"], r.get("embed_source", "port"), r.get("official_test_cams_bit_acc"),
                 r["heldout"]["bit_acc"], r["heldout"].get("tpr@n16"), r["train_views"]["bit_acc"],
                 r["embed_cost"]["psnr"], r.get("psnr_drop_vs_gt"), r.get("embed_seconds")] for r in runs]
        self.p(table(["run", "scene", "embedding", "official-camera bit acc", "held-out bit acc", "TPR n=16",
                      "train-view bit acc", "PSNR vs clean", "PSNR drop vs GT", "embed s"], rows))
        oc = [read_json(f) for f in sorted((self.ctx.out / "runs").glob("*/*/*/official_cams_metrics.json"))
              if self.is_main_run(f.parts[-4])]
        if oc:
            self.p("\nGuardSplat's own verification protocol: its 200 Blender test poses (30° ring, r = 4.03), "
                   "which neither the embedding of our decoders nor the attacker uses. `attacked_lam<λ_a>` = "
                   "after our l3 attack (optimised on our training views only).\n")
            rows = [[r["run"], r["scene"], m, v["bit_acc"], v.get("tpr@n1"), v.get("tpr@n4"), v.get("tpr@n16")]
                    for r in oc for m, v in r["models"].items()]
            self.p(table(["run", "scene", "model", "bit acc", "TPR n=1", "TPR n=4", "TPR n=16"], rows))

    def l1_edits(self) -> None:
        runs = [r for r in self._runs() if self.is_main_run(r["decoder"])]
        if not runs:
            return
        names_img = list(runs[0]["image_edits"])
        names_scn = list(runs[0]["scene_edits"])
        by_dec = defaultdict(list)
        for r in runs:
            by_dec[r["decoder"]].append(r)
        self.h("5. Level l1: ordinary edits (bit accuracy on held-out views, mean over test scenes)")
        rows = [[d] + [np.mean([r["image_edits"][n]["bit_acc"] for r in rs]) for n in names_img] for d, rs in by_dec.items()]
        self.p(table(["decoder"] + names_img, rows))
        self.p("\nTPR at n=16 under the same image edits:\n")
        rows = [[d] + [np.mean([r["image_edits"][n].get("tpr@n16", float("nan")) for r in rs]) for n in names_img]
                for d, rs in by_dec.items()]
        self.p(table(["decoder"] + names_img, rows))
        self.p("\n3D edits to the file (bit accuracy; PSNR vs ground truth in brackets):\n")
        rows = [[d] + [f"{np.mean([r['scene_edits'][n]['bit_acc'] for r in rs]):.3f} "
                       f"({np.mean([r['scene_edits'][n]['psnr_vs_gt'] for r in rs]):.1f})" for n in names_scn]
                for d, rs in by_dec.items()]
        self.p(table(["decoder"] + names_scn, rows))

    def l3_attack(self) -> list[dict]:
        rows, all_levels = [], []
        for f in sorted((self.ctx.out / "runs").glob("*/*/*/attack_metrics.json")):
            a = read_json(f)
            for lv in a["levels"]:
                all_levels.append({**lv, "decoder": a["decoder"], "scene": a["scene"],
                                   "marked_detected": a.get("marked_detected_pooled_all", True)})
                h = lv["heldout"]
                rows.append([a["decoder"], a["scene"], lv["lam_a"], lv["psnr_drop"], h["bce"], h["bit_acc"],
                             lv["train_views"]["bit_acc"], lv.get("target_bit_acc_heldout", float("nan")),
                             lv["view_gap"], h.get("tpr@n1"), h.get("tpr@n16"),
                             a.get("marked_detected_pooled_all", "?"), lv["removed"], lv["js_to_null"], lv["cost_ratio"]])
        if not rows:
            return []
        self.h("6. Level l3: white-box removal (Q2, Q3)")
        self.p("PSNR drop is against ground-truth photos on held-out views, relative to the marked scene. "
               "Target acc = bit accuracy against the attacker's target m' (half of the read bits flipped). "
               "Detected before = the marked scene passes the pooled test over all held-out views; "
               "removed = it did and the attacked scene does not. JS = Jensen–Shannon "
               "divergence (base 2) between matching-bit histograms of the attacked scene (random poses) and the null set. "
               "Cost = attack time / reconstruction time.\n")
        self.p(table(["decoder", "scene", "λ_a", "PSNR drop", "BCE", "bit acc held-out", "bit acc train",
                      "target acc held-out", "view gap", "TPR n=1", "TPR n=16", "detected before", "removed",
                      "JS to null", "cost"], rows))
        budgets = self.ctx.cfg["eval"]["budgets_db"]
        rsr = []
        for d in sorted({lv["decoder"] for lv in all_levels}):
            row = [d]
            for b in budgets:
                scenes = sorted({lv["scene"] for lv in all_levels if lv["decoder"] == d and lv["marked_detected"]})
                ok = [any(lv["removed"] and lv["psnr_drop"] <= b for lv in all_levels
                          if lv["decoder"] == d and lv["scene"] == s) for s in scenes]
                row.append(f"{np.mean(ok):.2f} ({sum(ok)}/{len(ok)})" if ok else "n/a (0 detectable)")
            rsr.append(row)
        self.p("\nRemoval success rate at a quality budget (among marked scenes that were detected before the "
               "attack: fraction with at least one attack strength that removes the mark within the budget):\n")
        self.p(table(["decoder"] + [f"≤ {b} dB" for b in budgets], rsr))
        for lv in all_levels:
            if lv["lam_a"] == 0:
                tgt = lv.get("target_bit_acc_train", float("nan"))
                self.check(f"{lv['decoder']}/{lv['scene']}: unconstrained l3 reaches its target on train views",
                           tgt >= 0.9, f"target bit acc (train views) {tgt:.3f}, owner-message bit acc "
                           f"{lv['train_views']['bit_acc']:.3f}")
        return all_levels

    def ablations(self) -> None:
        runs = [r for r in self._runs("*@ablate-*")]
        if not runs:
            return
        nan = {"bit_acc": float("nan")}
        rows = [[r["decoder"].split("@ablate-")[1], r["decoder"].split("@")[0], r["scene"], r["embed_cost"]["psnr"],
                 r["heldout"]["bce"], r["heldout"]["bit_acc"], r["heldout"].get("tpr@n16"), r["train_views"]["bit_acc"],
                 r.get("image_edits", {}).get("jpeg50", nan)["bit_acc"],
                 r.get("image_edits", {}).get("crop50", nan)["bit_acc"]] for r in runs]
        self.h("7. Ablations (one factor at a time; base/params_all/no_distortion/views1 on the validation scenes, "
               "pose-jitter and shift-EOT embedding on test scenes, see experiment log O7)")
        self.p(table(["variant", "decoder", "scene", "PSNR vs clean", "BCE", "held-out bit acc", "TPR n=16",
                      "embedding-view bit acc", "bit acc JPEG50", "bit acc crop50"], rows))

    def camerapath(self) -> None:
        f = self.ctx.out / "camerapath" / "default" / "metrics.json"
        if not f.exists():
            return
        m = read_json(f)
        self.h("8. Generative camera-path analysis (RealEstate10K-Cap)")
        ll = m.get("log_loss", {})
        self.p(table(["model", "val next-event log loss", "test", "val duration log loss"],
                     [[k, v["val"]["event_log_loss"], v["test"]["event_log_loss"], v["val"]["duration_log_loss"]]
                      for k, v in ll.items()]))
        diag = m.get("diagnostics", {})
        keys = ["event_js", "bigram_js", "trigram_js", "unique_bigram_ratio", "unique_trigram_ratio",
                "duplicate_rate_global", "edit_dist_nearest_train_mean_long", "edit_dist_exact_copy_rate_long",
                "duration_wasserstein", "mean_duration"]
        cols = [c for c in ("markov", "gru", "real_reference") if c in diag]
        rows = [[k] + [diag[c].get(k) if isinstance(diag[c].get(k), (int, float)) else None for c in cols] for k in keys]
        self.p("\nGenerated vs real continuations (500 test prefixes x 10 samples):\n")
        self.p(table(["diagnostic"] + cols, rows))
        self.p(f"\nFull diagnostics: `{f}`\n")
        rows = []
        for pf in sorted((self.ctx.out / "runs").glob("*/*/*/paths_metrics.json")):
            pm = read_json(pf)
            for name, v in pm["models"].items():
                rows.append([pm["decoder"], pm["scene"], name, v["path_frames"]["bit_acc"], v["heldout"]["bit_acc"],
                             v["path_frames"].get("tpr@n1"), v["heldout"].get("tpr@n1"), v["path_detect_rate"],
                             v["path_coverage"], v["heldout_coverage"]])
        if rows:
            self.p("\nVerification along 20 GRU-generated camera paths per scene vs the held-out capture cameras:\n")
            self.p(table(["decoder", "scene", "model", "bit acc (paths)", "bit acc (held-out)", "TPR n=1 (paths)",
                          "TPR n=1 (held-out)", "path-level detection", "coverage (paths)", "coverage (held-out)"], rows))

    def error_analysis(self, fig_dir: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import torch
        files = [f for f in sorted((self.ctx.out / "runs").glob("*/*/*/heldout_probs.pt")) if self.is_main_run(f.parts[-4])]
        if not files:
            return
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        rows = []
        for f in files:
            d = torch.load(f, weights_only=False)
            acc = ((d["probs"] > 0.5).float() == d["message"]).float().mean(1).numpy()
            dist = d["dist_to_train"].numpy()
            label = f"{f.parts[-4]}/{f.parts[-3]}"
            axes[0].scatter(dist, acc, s=10, alpha=0.6, label=label)
            per_bit = ((d["probs"] > 0.5).float() == d["message"]).float().mean(0).numpy()
            axes[1].plot(per_bit, marker=".", lw=1, label=label)
            r = np.corrcoef(dist, acc)[0, 1] if acc.std() > 0 else float("nan")
            rows.append([label, float(acc.mean()), float(acc.min()), r, int((per_bit < 0.9).sum())])
        axes[0].set_xlabel("distance to nearest training camera"); axes[0].set_ylabel("bit accuracy per view")
        axes[1].set_xlabel("bit index"); axes[1].set_ylabel("accuracy over held-out views")
        axes[1].legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(fig_dir / "error_analysis.png", dpi=150); plt.close(fig)
        self.h("9. Error analysis (held-out views)")
        self.p(table(["run", "mean bit acc", "worst view", "corr(dist, acc)", "#bits < 0.9"], rows))
        self.p(f"\n![error analysis]({self.fig_rel}/error_analysis.png)\n")

    def attack_figure(self, levels: list[dict], fig_dir: Path) -> None:
        if not levels:
            return
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for d in sorted({lv["decoder"] for lv in levels}):
            for s in sorted({lv["scene"] for lv in levels}):
                pts = sorted([(lv["psnr_drop"], lv["heldout"]["bit_acc"]) for lv in levels
                              if lv["decoder"] == d and lv["scene"] == s])
                if pts:
                    ax.plot(*zip(*pts), marker="o", label=f"{d}/{s}")
        ax.axhline(0.5, color="grey", ls=":", lw=1)
        ax.set_xlabel("PSNR drop vs ground truth (dB)"); ax.set_ylabel("held-out bit accuracy")
        ax.set_title("l3 quality-removal trade-off"); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(fig_dir / "l3_tradeoff.png", dpi=150); plt.close(fig)
        self.p(f"\n![l3 trade-off]({self.fig_rel}/l3_tradeoff.png)\n")

    def sanity_section(self) -> None:
        self.h("0. Sanity checks", 2)
        self.p("Unit-level checks (p = 0.5 gives BCE = ln 2, Bin(32, ½) thresholds, calibrated FPR on fair coins, "
               "renderer gradients) live in `tests/` and run with `pytest`.\n")
        self.p(table(["check", "pass", "detail"], [[n, ok, d] for n, ok, d in self.checks]))


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--out", default="results/initial_results.md")
    args = ap.parse_args(argv)
    ctx = make_context(args)
    out = Path(args.out)
    fig_rel = "figures" if out.stem in ("initial_results", "h100_results") else f"figures/{out.stem}"
    fig_dir = out.parent / fig_rel
    fig_dir.mkdir(parents=True, exist_ok=True)
    r = Report(ctx, fig_rel)
    r.reconstruction(); r.decoders(); r.calibration(); r.main_table(); r.guardsplat(); r.l1_edits()
    levels = r.l3_attack(); r.attack_figure(levels, fig_dir)
    r.ablations(); r.camerapath(); r.error_analysis(fig_dir)
    body = "".join(r.parts)
    r.parts = []
    r.sanity_section()
    header = (f"# GlassSplat: initial experiment results\n\nGenerated by `glasssplat report` from `{ctx.out}/` "
              f"with config `{args.config}`.\n")
    out.write_text(header + "".join(r.parts) + body)
    print(f"[report] wrote {out}  ({sum(ok for _, ok, _ in r.checks)}/{len(r.checks)} sanity checks pass)")


if __name__ == "__main__":
    main()
