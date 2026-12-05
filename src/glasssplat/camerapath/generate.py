from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from glasssplat.camerapath.events import EVENTS
from glasssplat.camerapath.models import EventModel


@dataclass
class PrefixTasks:
    ids: list[str]
    prefix_events: list[np.ndarray]
    prefix_durations: list[np.ndarray]
    real_events: list[np.ndarray]
    real_durations: list[np.ndarray]

    def __len__(self) -> int:
        return len(self.ids)


@dataclass
class Generated:
    events: list[list[np.ndarray]] = field(default_factory=list)
    durations: list[list[np.ndarray]] = field(default_factory=list)


def split_prefix(events: np.ndarray, durations: np.ndarray) -> tuple[np.ndarray, ...]:
    h = max(1, len(events) // 2)
    return events[:h], durations[:h], events[h:], durations[h:]


def make_prefix_tasks(events: Sequence[np.ndarray], durations: Sequence[np.ndarray], ids: Sequence[str],
                      n_prefixes: int, min_events: int, rng: np.random.Generator) -> PrefixTasks:
    eligible = np.array([i for i, e in enumerate(events) if len(e) >= max(2, min_events)])
    pick = np.sort(rng.choice(eligible, size=min(n_prefixes, len(eligible)), replace=False))
    tasks = PrefixTasks([], [], [], [], [])
    for i in pick:
        pe, pd, re_, rd = split_prefix(np.asarray(events[i]), np.asarray(durations[i]))
        tasks.ids.append(str(ids[i]))
        tasks.prefix_events.append(pe)
        tasks.prefix_durations.append(pd)
        tasks.real_events.append(re_)
        tasks.real_durations.append(rd)
    return tasks


def generate(model: EventModel, tasks: PrefixTasks, n_samples: int, rng: np.random.Generator) -> Generated:
    out = Generated()
    for pe, pd, re_ in zip(tasks.prefix_events, tasks.prefix_durations, tasks.real_events):
        ev, du = model.sample_many(pe, pd, len(re_), n_samples, rng)
        out.events.append(list(ev))
        out.durations.append(list(du))
    return out


def to_named(events: Sequence[int], durations: Sequence[int]) -> list[list]:
    return [[EVENTS[int(e)], int(d)] for e, d in zip(events, durations)]
