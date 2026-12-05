from __future__ import annotations

import copy
import time
from typing import Callable, Sequence

import numpy as np
import torch

from glasssplat.camerapath.models import EventModel, GRUEventModel, pad_batch

Split = tuple[Sequence[np.ndarray], Sequence[np.ndarray]]


def evaluate_log_loss(model: EventModel, split: Split) -> dict[str, float]:
    ev_lp, du_lp = model.score(*split)
    return {
        "event_log_loss": float(-ev_lp.mean()),
        "event_perplexity": float(np.exp(-ev_lp.mean())),
        "duration_log_loss": float(-du_lp.mean()),
        "n_predictions": int(len(ev_lp)),
    }


def _multi_event(split: Split) -> tuple[list, list]:
    keep = [i for i, e in enumerate(split[0]) if len(e) >= 2]
    return [split[0][i] for i in keep], [split[1][i] for i in keep]


def train_gru(
    model: GRUEventModel,
    train: Split,
    val: Split,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-5,
    duration_weight: float = 0.5,
    patience: int = 5,
    grad_clip: float = 1.0,
    seed: int = 0,
    log: Callable[..., None] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    tr_e, tr_d = _multi_event(train)
    net, dev = model.net, model.device
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        order = rng.permutation(len(tr_e))
        tot_e = tot_d = tot_n = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            ev, du, lens = pad_batch([tr_e[j] for j in idx], [tr_d[j] for j in idx],
                                     model.max_duration, model.max_len)
            nll_e, nll_d, n = net.losses(ev.to(dev), du.to(dev), lens.to(dev))
            loss = (nll_e + duration_weight * nll_d) / n.clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            tot_e += nll_e.item()
            tot_d += nll_d.item()
            tot_n += n.item()
        val_m = evaluate_log_loss(model, val)
        rec = {"epoch": epoch, "train_event_nll": tot_e / tot_n, "train_duration_nll": tot_d / tot_n,
               "val_event_log_loss": val_m["event_log_loss"],
               "val_duration_log_loss": val_m["duration_log_loss"], "epoch_s": time.time() - t0}
        history.append(rec)
        if log:
            log(epoch, **rec)
        if val_m["event_log_loss"] < best - 1e-4:
            best, best_state, bad = val_m["event_log_loss"], copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return {"history": history, "best_val_event_log_loss": best, "epochs_run": len(history)}
