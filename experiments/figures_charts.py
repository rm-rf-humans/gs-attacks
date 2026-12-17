"""Charts for the report (PDF) and the slides (PNG), read from the run's JSON files. Drawn at CVPR print size
(full width 6.9 in, one column 3.3 in). Error bars are one standard deviation over messages and seeds.

    python experiments/figures_charts.py --root outputs_final --out figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR = {"vit": "#0173B2", "cnn": "#D55E00", "spread_spectrum": "#029E73"}
MARK = {"vit": "o", "cnn": "s", "spread_spectrum": "^"}
NAME = {"vit": "ViT", "cnn": "CNN", "spread_spectrum": "Spread spectrum"}
DECS, SCENES = ["spread_spectrum", "cnn", "vit"], ["lego", "ship", "garden", "room"]
MODEL = {"unigram": "Unigram", "unigram_norepeat": "Unigram, no repeat", "markov": "Transition table", "gru": "GRU"}
RED = "#B3261E"
ACC = ["#B3261E", "#E9B44C", "#1F5FD6"]   # as in figures_analysis.py
FULL, COL = 6.9, 3.3
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
         "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
         "axes.grid": True, "grid.linestyle": ":", "grid.linewidth": 0.5, "grid.color": "0.75", "axes.axisbelow": True,
         "lines.linewidth": 1.2, "lines.markersize": 4, "errorbar.capsize": 2, "hatch.linewidth": 0.5,
         "legend.fancybox": False, "legend.edgecolor": "0.3", "legend.framealpha": 1, "legend.borderpad": 0.35, "patch.linewidth": 0.6, "pdf.fonttype": 42}


def runs(root, name="metrics.json", decs=DECS):
    return [json.loads(f.read_text()) for d in decs for f in sorted((root / "runs" / d).glob(f"*/*/{name}"))]


def line(d, **kw):
    return {"color": COLOR[d], "marker": MARK[d], "label": NAME[d], **kw}


def chance(ax):
    ax.axhline(0.5, color="k", lw=0.8, ls="--", zorder=1.5)


def panels(n, h, **kw):
    fig, axes = plt.subplots(1, n, figsize=(FULL, h), **{"sharey": True, **kw})
    return fig, axes


def letter(axes, titles):
    for a, ax, t in zip("abcdefgh", axes, titles):
        ax.set_title(f"({a}) {t}")


def top_legend(fig, ax, ncol, y=0.97, **kw):
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y), **kw)


def bars(ax, groups, series, width=0.8):
    """Grouped bars with black outlines. series: list of (label, values per group, style); values are lists of repeats."""
    w = width / len(series)
    for k, (lab, vals, kw) in enumerate(series):
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * w
        ax.bar(x, [np.mean(v) for v in vals], w, yerr=[np.std(v) for v in vals], edgecolor="k", label=lab, error_kw={"elinewidth": 0.7, "capthick": 0.7, "capsize": 1.5}, **kw)
    ax.set_xticks(range(len(groups)), groups)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)


def decoding(root):
    R = runs(root)
    fig, axes = panels(2, 1.9)
    for ax, key in zip(axes, ("train_views", "heldout")):
        bars(ax, SCENES, [(NAME[d], [[r[key]["bit_acc"] for r in R if r["scene"] == s and r["decoder"] == d] for s in SCENES], {"color": COLOR[d]}) for d in DECS])
        chance(ax)
        ax.set_ylim(0, 1.08)
    letter(axes, ["cameras used for embedding", "held-out cameras"])
    axes[0].set_ylabel("bit accuracy")
    top_legend(fig, axes[0], 3)
    return fig


def pose(root):
    rows = [r for r in json.loads((root / "pose_probe.json").read_text()) if r["probe"] == "pose"]
    fig, axes = panels(4, 1.75)
    for ax, s in zip(axes, SCENES):
        for d in DECS:
            p = [(r["deg"], r["bit_acc"]) for r in rows if r["scene"] == s and r["decoder"] == d]
            ax.plot(range(len(p)), [v for _, v in p], **line(d))
        chance(ax)
        ax.set(ylim=(0.42, 1.03), xticks=range(len(p)), xticklabels=[f"{x:g}" for x, _ in p], xlabel="camera moved by (°)")
    letter(axes, SCENES)
    axes[0].set_ylabel("bit accuracy")
    top_legend(fig, axes[0], 3)
    return fig


EDIT = {"jpeg50": "JPEG\n50", "noise0.05": "noise\n0.05", "blur1.0": "blur\n1 px", "crop50": "crop\n50%", "resize0.5": "resize\n0.5",
        "brightness+0.2": "bright.\n+0.2", "prune_rand25": "prune\n25%", "prune_rand50": "prune\n50%", "prune_lowopa25": "prune\nfaint 25%",
        "param_noise": "param.\nnoise", "drop_sh_rest": "drop\nSH 1–3"}


def edits(root):
    R = [r for r in runs(root) if r["scene"] in ("lego", "ship")]
    names = [("image_edits", n) for n in R[0]["image_edits"]] + [("scene_edits", n) for n in R[0]["scene_edits"]]
    fig, ax = plt.subplots(figsize=(FULL, 1.9))
    bars(ax, ["no edit"] + [EDIT[n] for _, n in names],
         [(NAME[d], [[r["heldout"]["bit_acc"] for r in R if r["decoder"] == d]] + [[r[g][n]["bit_acc"] for r in R if r["decoder"] == d] for g, n in names],
           {"color": COLOR[d]}) for d in DECS])
    chance(ax)
    for x in (0.5, 6.5):
        ax.axvline(x, color="k", lw=0.7)
    for x, t in ((3.5, "edits of the rendered image"), (9, "edits of the scene file")):
        ax.text(x, 1.06, t, ha="center", va="top", style="italic")
    ax.set(ylim=(0, 1.1), xlim=(-0.5, 11.5), ylabel="bit accuracy")
    top_legend(fig, ax, 3)
    return fig


def attack(root):
    """Owner's message before and after the attack, one point per marked scene and attack strength."""
    fig, axes = panels(3, 2.1, sharex=True)
    for ax, d in zip(axes, DECS):
        for r in runs(root, "attack_metrics.json", [d]):
            m = json.loads((root / "runs" / d / r["scene"] / f"m{r['message_id']}_s{r['seed']}" / "metrics.json").read_text())
            p = [(0, m["heldout"]["bit_acc"])] + [(v["psnr_drop"], v["heldout"]["bit_acc"]) for v in sorted(r["levels"], key=lambda v: -v["lam_a"])]
            ax.plot(*zip(*p), color="0.7", lw=0.6, zorder=2)
            for (x, y), mk, c in zip(p, "osD^", ("white", "#FDBE85", "#E6550D", "#7F2704")):
                ax.plot(x, y, mk, mfc=c, mec="k", mew=0.6, ms=4.5, zorder=3)
        chance(ax)
        ax.set_xlabel("PSNR lost by the attack (dB)")
    letter(axes, [NAME[d] for d in DECS])
    axes[0].set(ylabel="held-out bit accuracy", ylim=(0.35, 1.0))
    h = [plt.Line2D([], [], marker=k, ls="", mfc=c, mec="k", mew=0.6, ms=4.5) for k, c in zip("osD^", ("white", "#FDBE85", "#E6550D", "#7F2704"))]
    fig.legend(h, ["marked", r"$\lambda_a=30$", r"$\lambda_a=3$", r"$\lambda_a=0$"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    return fig


def distance(root):
    import torch
    fig, axes = panels(4, 1.85)
    for ax, s in zip(axes, SCENES):
        for d in DECS:
            X, Y = [], []
            for f in sorted((root / "runs" / d / s).glob("*/heldout_probs.pt")):
                h = torch.load(f, weights_only=False)
                X += h["dist_to_train"].tolist()
                Y += ((h["probs"] > 0.5).float() == h["message"]).float().mean(1).tolist()
            X, Y = np.array(X), np.array(Y)
            q = np.quantile(X, np.linspace(0, 1, 6)); b = np.clip(np.searchsorted(q, X, side="right") - 1, 0, 4)
            ax.scatter(X, Y, s=2, color=COLOR[d], alpha=0.25, lw=0)
            ax.plot([X[b == k].mean() for k in range(5)], [Y[b == k].mean() for k in range(5)], mec="k", mew=0.4, **line(d))
        chance(ax)
        ax.set(ylim=(0.2, 1.03), xlabel="distance to nearest\nembedding camera")
    letter(axes, SCENES)
    axes[0].set_ylabel("bit accuracy")
    top_legend(fig, axes[0], 3)
    return fig


def ablations(root):
    names = {"base": "base", "no_distortion": "no\ndistortion", "params_all": "all 59\nparams", "views1": "1 view\nper step"}
    fig, axes = panels(2, 1.9, sharey=False)
    get = lambda n, s: json.loads(next((root / "runs" / f"vit@ablate-{n}" / s).glob("*/metrics.json")).read_text())   # noqa: E731
    for ax, f, lab in ((axes[0], lambda r: r["heldout"]["bit_acc"], "held-out bit accuracy"), (axes[1], lambda r: r["embed_cost"]["psnr"], "PSNR vs. clean (dB)")):
        bars(ax, list(names.values()), [(s, [[f(get(n, s))] for n in names], kw) for s, kw in (("hotdog", {"color": COLOR["vit"]}), ("bonsai", {"color": "white", "hatch": "////"}))], 0.7)
        ax.set_ylabel(lab)
    chance(axes[0]); axes[0].set_ylim(0, 1); axes[1].set_ylim(0, 52); axes[1].axhline(42, color="k", lw=0.8, ls="--")
    letter(axes, ["decoding", "image quality"])
    top_legend(fig, axes[0], 2)
    return fig


def logloss(root):
    ll = json.loads((root / "camerapath/default/metrics.json").read_text())["log_loss"]
    v = [ll[n]["test"]["event_log_loss"] for n in MODEL]
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    ax.bar(range(4), v, 0.6, color=["white", "0.85", "0.6", COLOR["vit"]], edgecolor="k")
    for x, y in enumerate(v):
        ax.text(x, y + 0.03, f"{y:.3f}", ha="center")
    ax.set(xticks=range(4), xticklabels=[m.replace(" ", "\n", 1) for m in MODEL.values()], ylabel="test log loss (nats)", ylim=(0, 2.1))
    ax.tick_params(axis="x", length=0); ax.grid(axis="x", visible=False)
    return fig


EVENT = {"forward": ("#0173B2", ""), "turn_left": ("#DE8F05", "///"), "turn_right": ("#029E73", "\\\\\\"), "tilt": ("#CC78BC", "..."), "still": ("0.85", ""), "other": ("white", "xxx")}


def rollouts(root, clip="000115"):
    e = next(x for x in json.loads((root / "camerapath/default/examples.json").read_text()) if x["clip_id"] == clip)
    rows = [("real", e["real"])] + [(f"GRU {i + 1}", x) for i, x in enumerate(e["gru"])] + [(f"table {i + 1}", x) for i, x in enumerate(e["markov"])]
    fig, ax = plt.subplots(figsize=(FULL, 2.1))
    key = lambda n: "tilt" if n.startswith("tilt") else n if n in EVENT else "other"   # noqa: E731
    for y, (_, seq) in enumerate(rows):
        x = -sum(t for _, t in e["prefix"])
        for j, (n, t) in enumerate(e["prefix"] + seq):
            c, h = EVENT[key(n)]
            ax.barh(y, t, left=x, height=0.65, color=c, hatch=h, edgecolor="k", lw=0.5, alpha=0.35 if j < len(e["prefix"]) else 1)
            x += t
    ax.axvline(0, color="k", lw=1.2)
    ax.set(yticks=range(len(rows)), yticklabels=[n for n, _ in rows], xlabel="time (steps of 0.1 s); the shared prefix ends at 0")
    ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    h = [plt.Rectangle((0, 0), 1, 1, fc=c, hatch=k, ec="k", lw=0.5) for c, k in EVENT.values()]
    fig.legend(h, ["forward", "turn left", "turn right", "tilt", "still", "other"], loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.98))
    return fig


def events(root):
    s = json.loads((root / "camerapath/default/event_stats.json").read_text())["train"]["event_fraction"]
    it = sorted(s.items(), key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    ax.bar(range(len(it)), [100 * v for _, v in it], 0.7, color=COLOR["vit"], edgecolor="k")
    ax.set_xticks(range(len(it)), [k.replace("_", " ") for k, _ in it], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("share of events (%)"); ax.grid(axis="x", visible=False); ax.tick_params(axis="x", length=0)
    return fig


def pathcheck(root):
    R = {(r["decoder"], r["scene"]): r["models"] for r in runs(root, "paths_metrics.json")}
    fig, axes = panels(3, 1.9)
    for ax, d in zip(axes, DECS):
        bars(ax, SCENES, [(lab, [[R[d, s][k]["path_frames"]["bit_acc"]] for s in SCENES], kw) for k, lab, kw in
                          (("marked", "marked scene", {"color": COLOR["vit"]}), ("attacked_lam30", r"after the attack ($\lambda_a=30$)", {"color": "white", "hatch": "////"}))])
        chance(ax)
    letter(axes, [NAME[d] for d in DECS])
    axes[0].set(ylabel="bit accuracy on path frames", ylim=(0, 1.03))
    top_legend(fig, axes[0], 2)
    return fig


def tradeoff(root):
    """Embedding strength sweep on the validation scenes: what each decoder buys with image quality."""
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for d in DECS:
        t = json.loads((root / "decoders" / d / "embed_lambda.json").read_text())
        p = sorted((r["psnr_vs_clean"], r["bit_acc"], r["lam"]) for r in t["sweep"])
        ax.plot([x for x, _, _ in p], [y for _, y, _ in p], **line(d))
        ax.plot(*next(q[:2] for q in p if q[2] == t["lam"]), marker="*", ms=11, color=COLOR[d], mec="k", mew=0.6, zorder=4)
    ax.axvspan(29, 42, color="0.93", zorder=0); ax.axvline(42, color="k", lw=0.8, ls=":")
    ax.text(41.5, 0.715, "too visible", ha="right", va="top", style="italic")
    chance(ax)
    ax.set(xlabel="PSNR, marked vs. clean renders (dB)", ylabel="held-out bit accuracy", ylim=(0.47, 0.73), xlim=(29, 62))
    ax.legend(loc="upper right")
    return fig


def bitmaps(root, out):
    """Which of the 32 bits each view gets right, embedding views above held-out views."""
    Z = np.load(out / "allviews.npz")
    cmap = matplotlib.colors.ListedColormap([RED, "#CFE3F1"])
    fig, axes = panels(4, 2.1, sharey=False)
    for ax, (s, n) in zip(axes, (("lego", "marked"), ("lego", "attacked"), ("garden", "marked"), ("garden", "attacked"))):
        ok = ((Z[f"{s}/vit/{n}"] > 0.5) == (Z[f"{s}/vit/message"] > 0.5)).astype(int)
        held = Z[f"{s}/held"]
        a, b = ok[~held], ok[held]
        a = a[np.linspace(0, len(a) - 1, len(b)).astype(int)]
        ax.imshow(np.concatenate([a, b]), cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.axhline(len(a) - 0.5, color="k", lw=1.5)
        ax.set(xticks=[0, 7, 15, 23, 31], xticklabels=[1, 8, 16, 24, 32], yticks=[len(a) / 2, len(a) + len(b) / 2], xlabel=f"bit index\n{a.mean():.0%} / {b.mean():.0%} correct")
        ax.set_yticklabels(["embedding\nviews", "held-out\nviews"] if ax is axes[0] else ["", ""], rotation=90, va="center")
        ax.grid(False); ax.tick_params(axis="y", length=0)
    letter(axes, ["lego, marked", "lego, attacked", "garden, marked", "garden, attacked"])
    h = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="k", lw=0.5) for c in cmap.colors[::-1]]
    fig.legend(h, ["bit read correctly", "bit read wrongly"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.99))
    return fig


def scores(root, out):
    """Matching bits per single held-out view: unmarked, marked and attacked, object scenes."""
    Z = np.load(out / "allviews.npz")
    fig, axes = panels(3, 1.9, sharex=True)
    x = np.arange(33)
    for ax, d in zip(axes, DECS):
        h = np.array(json.loads((root / "null" / d / "calibration.json").read_text())["null_hist_n1"], float)
        ax.bar(x, h / h.sum(), 1, color="0.85", edgecolor="0.6", lw=0.3, label="unmarked")
        for n, c, hatch in (("marked", COLOR["vit"], "////"), ("attacked", RED, "\\\\\\\\")):
            k = np.concatenate([((Z[f"{s}/{d}/{n}"] > 0.5) == (Z[f"{s}/{d}/message"] > 0.5)).sum(1)[Z[f"{s}/held"]] for s in ("lego", "ship")])
            ax.bar(x, np.bincount(k, minlength=33) / len(k), 1, fill=False, edgecolor=c, hatch=hatch, lw=0.5, label=n)
        ax.axvline(25.5, color="k", lw=0.9, ls="--")
        ax.set(xlabel="matching bits (of 32)", xlim=(3, 32.5))
    letter(axes, [NAME[d] for d in DECS])
    axes[0].set_ylabel("fraction of views")
    top_legend(fig, axes[0], 3)
    return fig


def progress(root, out):
    """The white-box attack over its 1,000 steps on lego, read on held-out views."""
    P = json.loads((out / "analysis.json").read_text())["progress"]
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for d in ("vit", "cnn"):
        r = P[f"{d}/lego"]
        x = range(len(r))
        ax.plot(x, [q["owner"] for q in r], **line(d, label=f"{NAME[d]}, owner's $m$"))
        ax.plot(x[1:], [q["target"] for q in r[1:]], **line(d, ls="--", mfc="white", label=f"{NAME[d]}, target $m'$"))
    chance(ax)
    ax.set(xticks=list(x), xticklabels=[q["steps"] for q in r], xlabel="attack steps", ylabel="held-out bit accuracy", ylim=(0.4, 1.03))
    ax.legend(ncol=2, loc="upper center")
    return fig


def extras(root, study):
    return {(d, s): json.loads(f.read_text()) for d in DECS for s in SCENES
            for f in [root / "extras" / f"{study}_{d}_{s}.json"] if f.exists()}


SCENE_LS = {"lego": "-", "ship": "--", "garden": ":"}


def density(root):
    """Fewer embedding cameras: held-out accuracy against the distance to the nearest embedding camera."""
    D = extras(root, "density")
    sc = [s for s in SCENES if any(k[1] == s for k in D)]
    fig, axes = panels(len(sc), 1.95)
    for ax, s in zip(axes, sc):
        for d in ("cnn", "vit"):
            if (d, s) in D:
                r = D[d, s]; x = [q["distance"] for q in r]
                ax.plot(x, [q["heldout"]["bit_acc"] for q in r], **line(d, label=f"{NAME[d]}, held-out"))
                ax.plot(x, [q["seen"] for q in r], **line(d, ls=":", mfc="white", label=f"{NAME[d]}, embedding cameras"))
        chance(ax)
        ax.set(xlabel="median distance to nearest\nembedding camera / rig radius", ylim=(0.45, 1.03))
    letter(axes, sc)
    axes[0].set_ylabel("bit accuracy")
    top_legend(fig, axes[0], 4)
    return fig


def budget(root):
    """White-box attack with only k cameras."""
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for (d, s), r in extras(root, "budget").items():
        x = range(len(r))
        ax.plot(x, [q["heldout"]["bit_acc"] for q in r], **line(d, ls=SCENE_LS[s], mfc=COLOR[d] if s == "lego" else "white", label=f"{NAME[d]}, {s}"))
    chance(ax)
    ax.set(xticks=list(x), xticklabels=[str(q["views"]) for q in r[:-1]] + ["all"], xlabel="cameras used by the attacker", ylabel="held-out bit accuracy", ylim=(0.42, 0.95))
    ax.legend(ncol=2, loc="upper right")
    return fig


def pooling(root, out):
    """Detection rate against the number of pooled held-out views."""
    import torch

    from glasssplat.metrics.detection import pooled_scores, tpr_at_threshold
    Z = np.load(out / "allviews.npz")
    N = [1, 2, 4, 8, 16, 19]
    fig, axes = panels(4, 1.85)
    for ax, s in zip(axes, SCENES):
        for d in DECS:
            for n, kw in (("marked", {}), ("attacked", {"ls": ":", "mfc": "white"})):
                p = torch.from_numpy(Z[f"{s}/{d}/{n}"][Z[f"{s}/held"]]); m = torch.from_numpy(Z[f"{s}/{d}/message"])
                g = torch.Generator().manual_seed(0)
                y = [tpr_at_threshold(pooled_scores(p, m, min(k, len(p)), g, num_groups=None if k == 1 else 400), 26) for k in N]
                ax.plot(range(len(N)), y, **line(d, label=f"{NAME[d]}, {n}", **kw))
        ax.set(xticks=range(len(N)), xticklabels=N, xlabel="pooled views $n$", ylim=(-0.05, 1.08))
    letter(axes, SCENES)
    axes[0].set_ylabel("TPR at FPR $10^{-3}$")
    top_legend(fig, axes[0], 3)
    return fig


def qualitative(root, out):
    """Clean, marked and attacked held-out renders with amplified differences, ViT decoder."""
    G = json.loads((out / "analysis.json").read_text())["grid"]
    cols = [("clean", "clean"), ("vit_marked", "marked"), ("vit_marked_diff", r"|marked $-$ clean| $\times$10"), ("vit_attacked", "attacked"), ("vit_attacked_diff", r"|attacked $-$ clean| $\times$10")]
    rows = [("lego", (150, 30, 500, 520), (0.40, 0.43, 0.15)), ("garden", None, (0.42, 0.25, 0.13))]
    fig, axes = plt.subplots(2, 5, figsize=(FULL, 2.75), gridspec_kw={"wspace": 0.03, "hspace": 0.22})
    for r, (s, crop, (zx, zy, zw)) in enumerate(rows):
        for ax, (n, t) in zip(axes[r], cols):
            im = plt.imread(out / f"grid_{s}_{n}.png")[..., :3]
            if crop:
                x, y, w, h = crop[0], crop[1], crop[2], int(crop[2] * 420 / 648)
                im = im[y + 150:y + 150 + h, x:x + w]
            H, W = im.shape[:2]
            ax.imshow(im, aspect="auto")
            a, b, w = int(zx * W), int(zy * H), int(zw * W)
            ins = ax.inset_axes([0.66, 0.0, 0.34, 0.34 * W / H])
            ins.imshow(im[b:b + w, a:a + w]); ax.add_patch(plt.Rectangle((a, b), w, w, fill=False, ec="red", lw=0.9))
            for q in (ax, ins):
                q.set(xticks=[], yticks=[]); q.grid(False)
            ins.spines[:].set_color("red"); ins.spines[:].set_linewidth(0.9)
            if r == 0:
                ax.set_title(t)
            if n in ("vit_marked", "vit_attacked"):
                g = G[f"{s}_{n}"]
                ax.set_xlabel(f"{g['psnr']:.1f} dB / {g['bit_acc']:.0%} bits", labelpad=2)
        axes[r][0].set_ylabel(s)
    return fig


def cameras(root, out):
    """Every camera of the scene coloured by the share of bits it reads, ViT decoder."""
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.75), gridspec_kw={"wspace": 0.03})
    for ax, (s, n) in zip(axes, (("lego", "marked"), ("lego", "attacked"), ("garden", "marked"), ("garden", "attacked"))):
        ax.imshow(plt.imread(out / f"accmap_{s}_vit_{n}.png")); ax.set(xticks=[], yticks=[]); ax.grid(False)
    letter(axes, ["lego, marked", "lego, attacked", "garden, marked", "garden, attacked"])
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("acc", ACC)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0.5, 1), cm), ax=list(axes), fraction=0.012, pad=0.01)
    cb.set_label("bit accuracy", fontsize=8)
    return fig


def heat(root, out):
    """Which Gaussians carry the mark: colour change per Gaussian."""
    fig, axes = plt.subplots(1, 3, figsize=(COL * 1.0, 1.15), gridspec_kw={"wspace": 0.03})
    for ax, n in zip(axes, ("clean", "mark", "attack")):
        ax.imshow(plt.imread(out / f"heat_lego_{n}.png")); ax.set(xticks=[], yticks=[]); ax.grid(False)
    letter(axes, ["render", "mark", "attack"])
    return fig


CHARTS = [decoding, pose, edits, attack, distance, ablations, logloss, rollouts, events, pathcheck, tradeoff, bitmaps, scores, progress,
          density, budget, pooling, qualitative, cameras, heat]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="outputs_final", type=Path)
    ap.add_argument("--out", default="figures", type=Path)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    for f in CHARTS:
        if a.only and f.__name__ not in a.only:
            continue
        fig = f(a.root, a.out) if f in (bitmaps, scores, progress, pooling, qualitative, cameras, heat) else f(a.root)
        if f not in (qualitative, cameras, heat):
            fig.tight_layout(w_pad=1.2 if f is ablations else 0.6)
        for ext in ("pdf", "png"):
            fig.savefig(a.out / f"{f.__name__}.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=350)
        plt.close(fig)


if __name__ == "__main__":
    main()
