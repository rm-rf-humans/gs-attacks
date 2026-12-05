from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import torch
from torch import nn

ArrayLike = Sequence[int] | np.ndarray


def clip_durations(durations: ArrayLike, max_duration: int) -> np.ndarray:
    return np.clip(np.asarray(durations, dtype=np.int64), 1, max_duration)


def sample_categorical(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    probs = np.atleast_2d(probs)
    cdf = np.cumsum(probs, axis=1)
    u = rng.random(len(probs))[:, None] * cdf[:, -1:]
    return np.minimum((cdf < u).sum(axis=1), probs.shape[1] - 1)


def _log_normalise(x: np.ndarray, axis: int = -1) -> np.ndarray:
    with np.errstate(divide="ignore"):
        x = np.log(x)
    return x - np.logaddexp.reduce(x, axis=axis, keepdims=True)


class EventModel(ABC):
    n_events: int
    max_duration: int

    @abstractmethod
    def next_event_logprobs(self, prefix_events: ArrayLike, prefix_durations: ArrayLike) -> np.ndarray:
        pass

    @abstractmethod
    def sample_many(self, prefix_events: ArrayLike, prefix_durations: ArrayLike, n_steps: int,
                    n_samples: int, generator: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        pass

    def sample(self, prefix_events: ArrayLike, prefix_durations: ArrayLike, n_steps: int,
               generator: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        e, d = self.sample_many(prefix_events, prefix_durations, n_steps, 1, generator)
        return e[0], d[0]

    def score(self, events: Sequence[ArrayLike], durations: Sequence[ArrayLike]) -> tuple[np.ndarray, np.ndarray]:
        ev_lp, du_lp = [], []
        for e, d in zip(events, durations):
            d = clip_durations(d, self.max_duration)
            for t in range(1, len(e)):
                ev_lp.append(self.next_event_logprobs(e[:t], d[:t])[e[t]])
                du_lp.append(self.duration_logprobs(e[:t], d[:t], int(e[t]))[d[t] - 1])
        return np.asarray(ev_lp), np.asarray(du_lp)

    @abstractmethod
    def duration_logprobs(self, prefix_events: ArrayLike, prefix_durations: ArrayLike,
                          next_event: int) -> np.ndarray:
        pass


class _CountDurationMixin:
    n_events: int
    max_duration: int
    duration_logp: np.ndarray

    def _fit_durations(self, events: Sequence[ArrayLike], durations: Sequence[ArrayLike], k: float) -> None:
        counts = np.zeros((self.n_events, self.max_duration))
        e = np.concatenate([np.asarray(x, int) for x in events])
        d = np.concatenate([clip_durations(x, self.max_duration) for x in durations])
        np.add.at(counts, (e, d - 1), 1.0)
        self.duration_logp = _log_normalise(counts + k)

    def duration_logprobs(self, prefix_events: ArrayLike, prefix_durations: ArrayLike,
                          next_event: int) -> np.ndarray:
        return self.duration_logp[next_event]


class UnigramModel(_CountDurationMixin, EventModel):
    def __init__(self, n_events: int, max_duration: int = 50, k: float = 1.0, no_repeat: bool = False):
        self.n_events, self.max_duration, self.k, self.no_repeat = n_events, max_duration, k, no_repeat
        self.logp = np.full(n_events, -np.log(n_events))
        self.duration_logp = np.full((n_events, max_duration), -np.log(max_duration))

    def fit(self, events: Sequence[ArrayLike], durations: Sequence[ArrayLike]) -> "UnigramModel":
        targets = [np.asarray(e, int)[1:] for e in events if len(e) > 1]
        counts = np.bincount(np.concatenate(targets), minlength=self.n_events).astype(float)
        self.logp = _log_normalise(counts + self.k)
        self._fit_durations(events, durations, self.k)
        return self

    def next_event_logprobs(self, prefix_events: ArrayLike, prefix_durations: ArrayLike) -> np.ndarray:
        if not self.no_repeat:
            return self.logp.copy()
        lp = self.logp.copy()
        lp[int(prefix_events[-1])] = -np.inf
        return lp - np.logaddexp.reduce(lp)

    def sample_many(self, prefix_events, prefix_durations, n_steps, n_samples, generator):
        ev = np.zeros((n_samples, n_steps), dtype=np.int64)
        prev = np.full(n_samples, int(prefix_events[-1]))
        for t in range(n_steps):
            p = np.tile(np.exp(self.logp), (n_samples, 1))
            if self.no_repeat:
                p[np.arange(n_samples), prev] = 0.0
            ev[:, t] = prev = sample_categorical(p, generator)
        du = sample_categorical(np.exp(self.duration_logp[ev.ravel()]), generator).reshape(ev.shape) + 1
        return ev, du


class MarkovModel(_CountDurationMixin, EventModel):
    def __init__(self, n_events: int, max_duration: int = 50, k: float = 0.5, no_repeat: bool = True):
        self.n_events, self.max_duration, self.k, self.no_repeat = n_events, max_duration, k, no_repeat
        self.trans_logp = np.full((n_events, n_events), -np.log(n_events))
        self.duration_logp = np.full((n_events, max_duration), -np.log(max_duration))

    def fit(self, events: Sequence[ArrayLike], durations: Sequence[ArrayLike]) -> "MarkovModel":
        counts = np.zeros((self.n_events, self.n_events))
        for e in events:
            e = np.asarray(e, int)
            np.add.at(counts, (e[:-1], e[1:]), 1.0)
        counts = counts + self.k
        if self.no_repeat:
            np.fill_diagonal(counts, 0.0)
        self.trans_logp = _log_normalise(counts, axis=1)
        self.transition_counts = counts
        self._fit_durations(events, durations, self.k)
        return self

    def next_event_logprobs(self, prefix_events: ArrayLike, prefix_durations: ArrayLike) -> np.ndarray:
        return self.trans_logp[int(prefix_events[-1])].copy()

    def score(self, events, durations):
        ev_lp, du_lp = [], []
        for e, d in zip(events, durations):
            e = np.asarray(e, int)
            d = clip_durations(d, self.max_duration)
            ev_lp.append(self.trans_logp[e[:-1], e[1:]])
            du_lp.append(self.duration_logp[e[1:], d[1:] - 1])
        return np.concatenate(ev_lp), np.concatenate(du_lp)

    def sample_many(self, prefix_events, prefix_durations, n_steps, n_samples, generator):
        p_trans = np.exp(self.trans_logp)
        p_dur = np.exp(self.duration_logp)
        ev = np.zeros((n_samples, n_steps), dtype=np.int64)
        du = np.zeros((n_samples, n_steps), dtype=np.int64)
        prev = np.full(n_samples, int(prefix_events[-1]))
        for t in range(n_steps):
            ev[:, t] = prev = sample_categorical(p_trans[prev], generator)
            du[:, t] = sample_categorical(p_dur[prev], generator) + 1
        return ev, du


def pad_batch(events: Sequence[ArrayLike], durations: Sequence[ArrayLike], max_duration: int,
              max_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lens = [min(len(e), max_len) if max_len else len(e) for e in events]
    T = max(lens)
    ev = np.zeros((len(events), T), dtype=np.int64)
    du = np.ones((len(events), T), dtype=np.int64)
    for i, (e, d, L) in enumerate(zip(events, durations, lens)):
        ev[i, :L] = np.asarray(e)[:L]
        du[i, :L] = clip_durations(np.asarray(d)[:L], max_duration)
    return torch.from_numpy(ev), torch.from_numpy(du), torch.tensor(lens)


class GRUNet(nn.Module):
    def __init__(self, n_events: int, max_duration: int, embed_dim: int = 32, hidden: int = 128,
                 layers: int = 1, dropout: float = 0.1, no_repeat: bool = True):
        super().__init__()
        self.n_events, self.max_duration, self.no_repeat = n_events, max_duration, no_repeat
        self.embed = nn.Embedding(n_events, embed_dim)
        self.gru = nn.GRU(embed_dim + 1, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.event_head = nn.Linear(hidden, n_events)
        self.next_embed = nn.Embedding(n_events, embed_dim)
        self.duration_head = nn.Sequential(
            nn.Linear(hidden + embed_dim, hidden), nn.ReLU(), nn.Linear(hidden, max_duration))

    def tokens(self, ev: torch.Tensor, du: torch.Tensor) -> torch.Tensor:
        logd = torch.log1p(du.float()) / np.log1p(self.max_duration)
        return torch.cat([self.embed(ev), logd.unsqueeze(-1)], dim=-1)

    def forward(self, ev: torch.Tensor, du: torch.Tensor, h0: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        out, h = self.gru(self.tokens(ev, du), h0)
        return self.drop(out), h

    def event_logits(self, out: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        logits = self.event_head(out)
        if self.no_repeat:
            mask = nn.functional.one_hot(current, self.n_events).bool()
            logits = logits.masked_fill(mask, float("-inf"))
        return logits

    def duration_logits(self, out: torch.Tensor, next_event: torch.Tensor) -> torch.Tensor:
        return self.duration_head(torch.cat([out, self.next_embed(next_event)], dim=-1))

    def losses(self, ev: torch.Tensor, du: torch.Tensor, lengths: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out, _ = self(ev, du)
        out, cur, nxt, nxt_d = out[:, :-1], ev[:, :-1], ev[:, 1:], du[:, 1:]
        valid = torch.arange(ev.shape[1] - 1, device=ev.device)[None, :] < (lengths[:, None] - 1)
        ev_lp = torch.log_softmax(self.event_logits(out, cur), -1).gather(-1, nxt[..., None])[..., 0]
        du_lp = torch.log_softmax(self.duration_logits(out, nxt), -1).gather(-1, (nxt_d - 1)[..., None])[..., 0]
        # padded positions may hit the masked (-inf) self-transition; use where, not multiply
        zero = torch.zeros((), device=ev.device)
        return (-torch.where(valid, ev_lp, zero).sum(), -torch.where(valid, du_lp, zero).sum(),
                valid.sum())


class GRUEventModel(EventModel):
    def __init__(self, n_events: int, max_duration: int = 50, embed_dim: int = 32, hidden: int = 128,
                 layers: int = 1, dropout: float = 0.1, no_repeat: bool = True, max_len: int = 64,
                 device: str | torch.device = "cpu"):
        self.n_events, self.max_duration, self.max_len = n_events, max_duration, max_len
        self.device = torch.device(device)
        self.net = GRUNet(n_events, max_duration, embed_dim, hidden, layers, dropout, no_repeat).to(self.device)

    def fit(self, train: tuple[Sequence, Sequence], val: tuple[Sequence, Sequence], **train_kwargs) -> dict:
        from glasssplat.camerapath.train import train_gru  # local import avoids a cycle
        return train_gru(self, train, val, **train_kwargs)

    @torch.no_grad()
    def _encode(self, prefix_events: ArrayLike, prefix_durations: ArrayLike):
        self.net.eval()
        ev, du, _ = pad_batch([prefix_events], [prefix_durations], self.max_duration)
        out, h = self.net(ev.to(self.device), du.to(self.device))
        return out[:, -1], h, ev[:, -1].to(self.device)

    @torch.no_grad()
    def next_event_logprobs(self, prefix_events, prefix_durations):
        out, _, cur = self._encode(prefix_events, prefix_durations)
        return torch.log_softmax(self.net.event_logits(out, cur), -1)[0].cpu().double().numpy()

    @torch.no_grad()
    def duration_logprobs(self, prefix_events, prefix_durations, next_event):
        out, _, _ = self._encode(prefix_events, prefix_durations)
        nxt = torch.tensor([next_event], device=self.device)
        return torch.log_softmax(self.net.duration_logits(out, nxt), -1)[0].cpu().double().numpy()

    @torch.no_grad()
    def score(self, events, durations, batch_size: int = 1024):
        self.net.eval()
        ev_all, du_all = [], []
        for i in range(0, len(events), batch_size):
            ev, du, lens = pad_batch(events[i:i + batch_size], durations[i:i + batch_size],
                                     self.max_duration, self.max_len)
            ev, du, lens = ev.to(self.device), du.to(self.device), lens.to(self.device)
            out, _ = self.net(ev, du)
            out, cur, nxt, nxt_d = out[:, :-1], ev[:, :-1], ev[:, 1:], du[:, 1:]
            ev_lp = torch.log_softmax(self.net.event_logits(out, cur), -1).gather(-1, nxt[..., None])[..., 0]
            du_lp = torch.log_softmax(self.net.duration_logits(out, nxt), -1).gather(-1, (nxt_d - 1)[..., None])[..., 0]
            valid = torch.arange(ev.shape[1] - 1, device=self.device)[None, :] < (lens[:, None] - 1)
            ev_all.append(ev_lp[valid].cpu().double().numpy())
            du_all.append(du_lp[valid].cpu().double().numpy())
        return np.concatenate(ev_all), np.concatenate(du_all)

    @torch.no_grad()
    def sample_many(self, prefix_events, prefix_durations, n_steps, n_samples, generator):
        out, h, cur = self._encode(prefix_events, prefix_durations)
        out, h, cur = out.repeat(n_samples, 1), h.repeat(1, n_samples, 1), cur.repeat(n_samples)
        ev = np.zeros((n_samples, n_steps), dtype=np.int64)
        du = np.zeros((n_samples, n_steps), dtype=np.int64)
        for t in range(n_steps):
            p_e = torch.softmax(self.net.event_logits(out, cur), -1).cpu().double().numpy()
            e = torch.from_numpy(sample_categorical(p_e, generator)).to(self.device)
            p_d = torch.softmax(self.net.duration_logits(out, e), -1).cpu().double().numpy()
            d = torch.from_numpy(sample_categorical(p_d, generator) + 1).to(self.device)
            ev[:, t], du[:, t] = e.cpu().numpy(), d.cpu().numpy()
            step_out, h = self.net(e[:, None], d[:, None], h)
            out, cur = step_out[:, -1], e
        return ev, du

    def state_dict(self) -> dict:
        return self.net.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.net.load_state_dict(state)
