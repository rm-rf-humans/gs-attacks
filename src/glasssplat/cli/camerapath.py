"""``python -m glasssplat.cli.camerapath``: the full generative camera-path pipeline.

Stages (all outputs go to ``<out_root>/<run_name>/``):

1. events      -- step features for train/val/test, thresholds fit on train,
                  event sequences; writes ``thresholds.json``, ``step_stats.json``,
                  ``event_stats.json``.
2. models      -- unigram baselines, Markov table, GRU (``gru.pt``, ``log.jsonl``).
3. log loss    -- next-event (and duration) log loss on val and test.
4. generation  -- 500 test prefixes x 10 sampled continuations per model.
5. diagnostics -- JS divergences, diversity, memorisation, duration Wasserstein.
6. outputs     -- ``metrics.json``, ``generated_paths.json``, ``examples.json`` / ``examples.txt``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from glasssplat.camerapath.dataset import SPLITS, LabelledSplit, label_split, load_step_features, smoothed_features
from glasssplat.camerapath.diagnostics import compare_continuations, real_reference_stats
from glasssplat.camerapath.events import EVENTS, N_EVENTS, EventThresholds, fit_thresholds
from glasssplat.camerapath.generate import Generated, PrefixTasks, generate, make_prefix_tasks, to_named
from glasssplat.camerapath.models import EventModel, GRUEventModel, MarkovModel, UnigramModel
from glasssplat.camerapath.to_poses import compute_step_stats, save_step_stats
from glasssplat.camerapath.train import evaluate_log_loss
from glasssplat.utils.config import load_config
from glasssplat.utils.logging import RunLogger
from glasssplat.utils.seed import seed_everything


def build_events(cfg: dict) -> tuple[EventThresholds, dict[str, LabelledSplit]]:
    dc, ec = cfg["data"], cfg["events"]
    raw = {s: load_step_features(dc["root"], s, dc["fps"], dc.get("use_cache", True)) for s in SPLITS}
    th = fit_thresholds(smoothed_features(raw["train"], ec["smooth_window"]),
                        ec["still_quantile"], ec["smooth_window"], dc["fps"])
    return th, {s: label_split(raw[s], th) for s in SPLITS}


def event_statistics(splits: dict[str, LabelledSplit]) -> dict:
    out = {}
    for s, ls in splits.items():
        steps = np.bincount(ls.step_labels, minlength=N_EVENTS)
        toks = np.bincount(np.concatenate(ls.events), minlength=N_EVENTS)
        lens = np.array([len(e) for e in ls.events])
        durs = np.concatenate(ls.durations)
        out[s] = {
            "n_clips": len(ls), "n_steps": int(steps.sum()), "n_events": int(toks.sum()),
            "step_fraction": {e: float(v) for e, v in zip(EVENTS, steps / steps.sum())},
            "event_fraction": {e: float(v) for e, v in zip(EVENTS, toks / toks.sum())},
            "events_per_clip": {"mean": float(lens.mean()), "median": float(np.median(lens)),
                                "p90": float(np.quantile(lens, 0.9)), "max": int(lens.max()),
                                "frac_single_event": float(np.mean(lens == 1))},
            "duration_steps": {"mean": float(durs.mean()), "median": float(np.median(durs)),
                               "p90": float(np.quantile(durs, 0.9))},
        }
    return out


def fit_models(cfg: dict, train: LabelledSplit, val: LabelledSplit, log: RunLogger) -> dict[str, EventModel]:
    mc, gc = cfg["model"], cfg["gru"]
    tr, va = (train.events, train.durations), (val.events, val.durations)
    models: dict[str, EventModel] = {
        "unigram": UnigramModel(N_EVENTS, mc["max_duration"], mc["unigram_k"], no_repeat=False).fit(*tr),
        "unigram_norepeat": UnigramModel(N_EVENTS, mc["max_duration"], mc["unigram_k"], no_repeat=True).fit(*tr),
        "markov": MarkovModel(N_EVENTS, mc["max_duration"], mc["markov_k"], mc["no_repeat"]).fit(*tr),
    }
    gru = GRUEventModel(N_EVENTS, mc["max_duration"], gc["embed_dim"], gc["hidden"], gc["layers"],
                        gc["dropout"], mc["no_repeat"], gc["max_len"], gc["device"])
    hist = gru.fit(tr, va, epochs=gc["epochs"], batch_size=gc["batch_size"], lr=gc["lr"],
                   weight_decay=gc["weight_decay"], duration_weight=gc["duration_weight"],
                   patience=gc["patience"], seed=cfg["seed"], log=log.log)
    torch.save(gru.state_dict(), log.dir / "gru.pt")
    log.save_json("gru_history.json", hist)
    models["gru"] = gru
    return models


def evaluate_models(models: dict[str, EventModel], splits: dict[str, LabelledSplit]) -> dict:
    return {name: {s: evaluate_log_loss(m, (splits[s].events, splits[s].durations)) for s in ("val", "test")}
            for name, m in models.items()}


def run_diagnostics(cfg: dict, tasks: PrefixTasks, gens: dict[str, Generated], train: LabelledSplit,
                    rng: np.random.Generator) -> dict:
    dg = cfg["diagnostics"]
    sub = rng.choice(len(train), size=min(dg["train_subsample"], len(train)), replace=False)
    train_sub = [train.events[i] for i in sub]
    out = {"real_reference": real_reference_stats(tasks.real_events, tasks.real_durations, train_sub,
                                                  dg["edit_max_len"], dg["edit_long_min"])}
    for name, g in gens.items():
        out[name] = compare_continuations(g.events, g.durations, tasks.real_events, tasks.real_durations,
                                          train_sub, N_EVENTS, EVENTS, dg["edit_n_queries"],
                                          dg["edit_max_len"], rng, dg["edit_long_min"])
    return out


def generated_paths_json(tasks: PrefixTasks, gens: dict[str, Generated], n: int, th: EventThresholds) -> dict:
    paths = []
    for i in range(min(n, len(tasks))):
        for model, g in gens.items():
            e = np.r_[tasks.prefix_events[i], g.events[i][0]]
            d = np.r_[tasks.prefix_durations[i], g.durations[i][0]]
            paths.append({"clip_id": tasks.ids[i], "model": model, "sample": 0,
                          "prefix_len": len(tasks.prefix_events[i]),
                          "events": [EVENTS[k] for k in e], "durations": [int(x) for x in d]})
    return {"fps": th.fps, "duration_unit": f"1/{th.fps:g} s steps", "step_stats": "step_stats.json",
            "note": "events/durations = real test prefix followed by a generated continuation; "
                    "feed to glasssplat.camerapath.to_poses.events_to_poses", "paths": paths}


def examples_json(tasks: PrefixTasks, gens: dict[str, Generated], n: int, k: int = 3) -> list[dict]:
    return [{"clip_id": tasks.ids[i],
             "prefix": to_named(tasks.prefix_events[i], tasks.prefix_durations[i]),
             "real": to_named(tasks.real_events[i], tasks.real_durations[i]),
             **{m: [to_named(g.events[i][j], g.durations[i][j]) for j in range(min(k, len(g.events[i])))]
                for m, g in gens.items()}}
            for i in range(min(n, len(tasks)))]


def format_examples(examples: list[dict]) -> str:
    def fmt(seq: list) -> str:
        return " ".join(f"{e}({d})" for e, d in seq)
    lines = []
    for ex in examples:
        lines.append(f"clip {ex['clip_id']}\n  prefix : {fmt(ex['prefix'])}\n  real   : {fmt(ex['real'])}")
        for m in (k for k in ex if k not in ("clip_id", "prefix", "real")):
            lines += [f"  {m:<7}: {fmt(s)}" for s in ex[m]]
        lines.append("")
    return "\n".join(lines)


def run(cfg: dict) -> dict:
    t0 = time.time()
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    log = RunLogger(Path(cfg["out_root"]) / cfg["run_name"], cfg)

    th, splits = build_events(cfg)
    th.to_json(log.dir / "thresholds.json")
    save_step_stats(compute_step_stats(splits["train"].step_feats, splits["train"].step_labels, th),
                    log.dir / "step_stats.json")
    ev_stats = event_statistics(splits)
    log.save_json("event_stats.json", ev_stats)
    print(f"[camerapath] events built in {time.time() - t0:.1f}s; thresholds {th}")

    models = fit_models(cfg, splits["train"], splits["val"], log)
    log_loss = evaluate_models(models, splits)
    for name, r in log_loss.items():
        print(f"[camerapath] {name:<17} val {r['val']['event_log_loss']:.4f}  test {r['test']['event_log_loss']:.4f}")

    gc = cfg["generation"]
    tasks = make_prefix_tasks(splits["test"].events, splits["test"].durations, splits["test"].ids,
                              gc["n_prefixes"], gc["min_events"], rng)
    gens = {m: generate(models[m], tasks, gc["n_samples"], rng) for m in ("markov", "gru")}
    diags = run_diagnostics(cfg, tasks, gens, splits["train"], rng)

    oc = cfg["output"]
    log.save_json("generated_paths.json", generated_paths_json(tasks, gens, oc["n_saved_paths"], th))
    examples = examples_json(tasks, gens, oc["n_examples"])
    log.save_json("examples.json", examples)
    (log.dir / "examples.txt").write_text(format_examples(examples))

    metrics = {"thresholds": th.__dict__, "log_loss": log_loss, "diagnostics": diags,
               "event_distribution": {s: ev_stats[s]["event_fraction"] for s in SPLITS},
               "step_distribution": {s: ev_stats[s]["step_fraction"] for s in SPLITS},
               "generation": {"n_prefixes": len(tasks), "n_samples": gc["n_samples"],
                              "mean_prefix_len": float(np.mean([len(p) for p in tasks.prefix_events])),
                              "mean_remainder_len": float(np.mean([len(r) for r in tasks.real_events]))},
               "runtime_s": time.time() - t0}
    log.save_json("metrics.json", metrics)
    log.close()
    print(f"[camerapath] done in {metrics['runtime_s']:.1f}s -> {log.dir}")
    return metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/camerapath.yaml")
    ap.add_argument("-s", "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="dotted config override, repeatable, e.g. -s gru.epochs=5 -s run_name=quick")
    args = ap.parse_args(argv)
    run(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
