from __future__ import annotations

import numpy as np
import pytest

from glasssplat.camerapath import diagnostics as dg
from glasssplat.camerapath.events import (
    EVENT_TO_ID,
    EVENTS,
    N_EVENTS,
    EventThresholds,
    label_steps,
    rotation_from_yaw_pitch,
    run_length_decode,
    run_length_encode,
    step_features,
    subsample_indices,
    traj12_to_c2w,
    yaw_pitch_from_rotation,
)
from glasssplat.camerapath.generate import make_prefix_tasks, split_prefix
from glasssplat.camerapath.models import GRUEventModel, MarkovModel, UnigramModel
from glasssplat.camerapath.to_poses import compute_step_stats, events_to_poses

TH = EventThresholds(t_ref=0.05, r_ref=0.01, still=0.5, still_quantile=0.1, smooth_window=1, fps=10.0)


def _integrate(n: int, t_local: np.ndarray, yaw: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    rel = np.eye(4)
    rel[:3, :3] = rotation_from_yaw_pitch(yaw, pitch)
    rel[:3, 3] = t_local
    poses = [np.eye(4)]
    for _ in range(n):
        poses.append(poses[-1] @ rel)
    return np.stack(poses)


def _to_traj12(c2w: np.ndarray) -> np.ndarray:
    r = c2w[:, :3, :3]
    return np.concatenate([c2w[:, :3, 3], np.zeros((len(c2w), 3)), r[:, :, 0], r[:, :, 1]], axis=1)


def test_traj12_roundtrip():
    c2w = _integrate(5, np.array([0.01, 0.0, -0.05]), yaw=0.02, pitch=-0.01)
    np.testing.assert_allclose(traj12_to_c2w(_to_traj12(c2w)), c2w, atol=1e-9)


def test_yaw_pitch_inverse():
    for yaw, pitch in [(0.3, 0.0), (-0.2, 0.1), (0.05, -0.4)]:
        y, p = yaw_pitch_from_rotation(rotation_from_yaw_pitch(yaw, pitch))
        assert y == pytest.approx(yaw) and p == pytest.approx(pitch)


@pytest.mark.parametrize("t_local,yaw,pitch,expected", [
    ([0, 0, -0.05], 0.0, 0.0, "forward"),
    ([0, 0, 0.05], 0.0, 0.0, "backward"),
    ([-0.05, 0, 0], 0.0, 0.0, "left"),
    ([0, 0.05, 0], 0.0, 0.0, "up"),
    ([0, 0, 0], 0.02, 0.0, "turn_left"),
    ([0, 0, 0], -0.02, 0.0, "turn_right"),
    ([0, 0, 0], 0.0, 0.02, "tilt_up"),
    ([0, 0, 0], 0.0, -0.02, "tilt_down"),
    ([0.001, 0, 0], 0.0, 0.0, "still"),
])
def test_label_pure_motion(t_local, yaw, pitch, expected):
    c2w = _integrate(8, np.array(t_local, float), yaw, pitch)
    labels = label_steps(step_features(c2w), TH)
    assert (labels == EVENT_TO_ID[expected]).all()


def test_forward_motion_survives_world_rotation():
    c2w = _integrate(6, np.array([0.0, 0.0, -0.05]))
    world = np.eye(4)
    world[:3, :3] = rotation_from_yaw_pitch(1.0, 0.3)
    labels = label_steps(step_features(world @ c2w), TH)
    assert (labels == EVENT_TO_ID["forward"]).all()


def test_subsample_indices_30fps_to_10fps():
    ts = (np.arange(31) * 1e6 / 30).astype(np.int64)
    np.testing.assert_array_equal(subsample_indices(ts, 10.0), np.arange(0, 31, 3))


def test_step_features_rescale_by_time_gap():
    c2w = _integrate(2, np.array([0.0, 0.0, -0.1]))
    f = step_features(c2w, timestamps_us=[0, 200_000, 300_000], fps=10.0)
    np.testing.assert_allclose(f[:, 2], [-0.05, -0.1], atol=1e-9)


def test_run_length_merging():
    e, d = run_length_encode([1, 1, 1, 7, 7, 0, 1, 1])
    np.testing.assert_array_equal(e, [1, 7, 0, 1])
    np.testing.assert_array_equal(d, [3, 2, 1, 2])
    np.testing.assert_array_equal(run_length_decode(e, d), [1, 1, 1, 7, 7, 0, 1, 1])
    assert len(run_length_encode([])[0]) == 0


def test_js_divergence_properties():
    p = np.array([0.2, 0.3, 0.5])
    assert dg.js_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    assert dg.js_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)
    seqs = [[1, 2, 3], [3, 2, 1, 2]]
    assert dg.ngram_js(seqs, seqs, 2) == pytest.approx(0.0, abs=1e-12)
    assert dg.event_frequency_js(seqs, seqs, N_EVENTS) == pytest.approx(0.0, abs=1e-12)


def test_diversity_and_edit_distance():
    assert dg.unique_ngram_ratio([[1, 2, 1, 2]], 2) == pytest.approx(2 / 3)
    assert dg.duplicate_rate([[[1, 2], [1, 2]], [[1], [2]]]) == pytest.approx(0.25)
    cand = np.array([[1, 2, 3], [1, 5, 3], [4, 4, 4]])
    np.testing.assert_array_equal(dg.levenshtein_to_many([1, 2, 3], cand), [0, 1, 3])
    for row in cand:
        assert dg.levenshtein([2, 2, 3], row) == dg.levenshtein_to_many([2, 2, 3], row[None])[0]
    ed = dg.nearest_train_edit_distance([[2, 3], [9, 9]], [[1, 2, 3, 4]])
    np.testing.assert_allclose(ed, [0.0, 1.0])
    assert dg.duration_wasserstein([[1, 2]], [[1, 2]]) == pytest.approx(0.0)


def _toy_corpus(n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    cycle = [EVENT_TO_ID[e] for e in ("forward", "turn_left", "forward", "turn_right")]
    ev, du = [], []
    for _ in range(n):
        start, L = rng.integers(4), rng.integers(3, 9)
        ev.append(np.array([cycle[(start + i) % 4] for i in range(L)]))
        du.append(rng.integers(1, 20, size=L))
    return ev, du


def test_markov_fit_and_sampling_shape():
    ev, du = _toy_corpus()
    m = MarkovModel(N_EVENTS, max_duration=30, k=0.01).fit(ev, du)
    lp = m.next_event_logprobs([EVENT_TO_ID["turn_left"]], [3])
    assert np.isclose(np.exp(lp).sum(), 1.0)
    assert np.argmax(lp) == EVENT_TO_ID["forward"]
    assert lp[EVENT_TO_ID["turn_left"]] == -np.inf
    rng = np.random.default_rng(0)
    e, d = m.sample_many([1, 7], [5, 5], n_steps=6, n_samples=4, generator=rng)
    assert e.shape == d.shape == (4, 6)
    assert (d >= 1).all() and (d <= 30).all() and (e[:, 0] != 7).all()
    e1, d1 = m.sample([1], [2], 3, rng)
    assert e1.shape == d1.shape == (3,)


def test_markov_beats_unigram_on_structured_data():
    ev, du = _toy_corpus()
    uni = UnigramModel(N_EVENTS, 30).fit(ev, du)
    mk = MarkovModel(N_EVENTS, 30, k=0.1).fit(ev, du)
    assert -mk.score(ev, du)[0].mean() < -uni.score(ev, du)[0].mean()


def test_gru_interface_and_short_training():
    ev, du = _toy_corpus(120)
    gru = GRUEventModel(N_EVENTS, max_duration=30, embed_dim=8, hidden=16)
    hist = gru.fit((ev, du), (ev, du), epochs=3, batch_size=32, lr=1e-2, patience=3)
    assert hist["epochs_run"] >= 1
    ev_lp, du_lp = gru.score(ev, du)
    assert len(ev_lp) == sum(len(e) - 1 for e in ev) and np.isfinite(ev_lp).all()
    assert np.isclose(np.exp(gru.next_event_logprobs(ev[0][:2], du[0][:2])).sum(), 1.0)
    e, d = gru.sample_many(ev[0][:2], du[0][:2], 5, 3, np.random.default_rng(1))
    assert e.shape == d.shape == (3, 5) and (d >= 1).all()


def test_prefix_split_and_tasks():
    pe, pd, re_, rd = split_prefix(np.arange(5), np.ones(5, int))
    assert len(pe) == 2 and len(re_) == 3
    ev, du = _toy_corpus(50)
    tasks = make_prefix_tasks(ev, du, [str(i) for i in range(50)], 10, 3, np.random.default_rng(0))
    assert len(tasks) == 10
    assert all(len(p) + len(r) >= 3 and len(r) >= 1 for p, r in zip(tasks.prefix_events, tasks.real_events))


def _synthetic_step_stats() -> dict:
    feats, labels = [], []
    motions = {"still": ([0, 0, 0], 0, 0), "forward": ([0, 0, -0.05], 0, 0), "backward": ([0, 0, 0.05], 0, 0),
               "left": ([-0.05, 0, 0], 0, 0), "right": ([0.05, 0, 0], 0, 0), "up": ([0, 0.05, 0], 0, 0),
               "down": ([0, -0.05, 0], 0, 0), "turn_left": ([0, 0, -0.01], 0.02, 0),
               "turn_right": ([0, 0, -0.01], -0.02, 0), "tilt_up": ([0, 0, 0], 0, 0.02),
               "tilt_down": ([0, 0, 0], 0, -0.02)}
    for name, (t, y, p) in motions.items():
        f = step_features(_integrate(4, np.array(t, float), y, p))
        feats.append(f)
        labels.append(label_steps(f, TH))
    return compute_step_stats(np.concatenate(feats), np.concatenate(labels), TH)


def test_events_to_poses_roundtrip():
    stats = _synthetic_step_stats()
    events = ["forward", "turn_left", "still", "tilt_up", "right", "turn_right", "down", "backward"]
    durations = [5, 3, 2, 4, 3, 6, 2, 3]
    start = np.eye(4)
    start[:3, :3] = rotation_from_yaw_pitch(0.7, -0.2)
    start[:3, 3] = [1.0, 2.0, 3.0]
    scale = 2.5  # arbitrary scene scale: thresholds must scale with it
    poses = events_to_poses(events, durations, start, stats, scale)
    assert poses.shape == (1 + sum(durations), 4, 4)
    np.testing.assert_allclose(poses[0], start)
    np.testing.assert_allclose(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3],
                               np.broadcast_to(np.eye(3), (len(poses), 3, 3)), atol=1e-9)
    th = EventThresholds(scale, TH.r_ref, TH.still, 0.1, 1, 10.0)
    e, d = run_length_encode(label_steps(step_features(poses), th))
    assert [EVENTS[k] for k in e] == events
    np.testing.assert_array_equal(d, durations)


def test_per_sample_mean_matches_real_set_size():
    groups = [[[1, 2], [1, 2]], [[3, 4], [1, 2]]]
    assert dg.per_sample_mean(groups, dg.global_duplicate_rate) == pytest.approx(0.25)
