import math

import numpy as np
import torch

from glasssplat.metrics.bits import bit_accuracy, bit_log_loss, matching_bits
from glasssplat.metrics.detection import (binomial_tail, binomial_threshold, calibrate_threshold,
                                          majority_vote, tpr_at_threshold)
from glasssplat.metrics.divergence import js_divergence
from glasssplat.metrics.image import psnr, ssim


def test_constant_half_decoder_gives_ln2_and_chance():
    m = torch.randint(0, 2, (32,)).float()
    p = torch.full((100, 32), 0.5)
    assert math.isclose(bit_log_loss(p, m), math.log(2), rel_tol=1e-9)
    # p = 0.5 is thresholded as 0, so accuracy equals the fraction of zero bits
    assert math.isclose(bit_accuracy(p, m), float((m == 0).float().mean()))


def test_perfect_decoder():
    m = torch.randint(0, 2, (32,)).float()
    p = m.expand(10, 32).clone()
    assert bit_log_loss(p, m) < 1e-5
    assert bit_accuracy(p, m) == 1.0
    assert (matching_bits(p, m) == 32).all()


def test_binomial_reference_values():
    assert abs(binomial_tail(32, 26) - 2.7e-4) < 0.2e-4
    assert abs(binomial_tail(32, 25) - 1.05e-3) < 0.05e-3
    assert binomial_threshold(32, 1e-3) == 26


def test_calibrated_threshold_controls_fpr_on_fair_coins():
    rng = np.random.default_rng(0)
    null = rng.binomial(32, 0.5, size=200_000)
    tau = calibrate_threshold(null, 32, 1e-3)
    assert tau >= 26
    fresh = rng.binomial(32, 0.5, size=200_000)
    assert tpr_at_threshold(fresh, tau) <= 1.5e-3


def test_majority_vote_recovers_noisy_bits():
    g = torch.Generator().manual_seed(0)
    m = torch.randint(0, 2, (32,), generator=g).float()
    flips = torch.rand(64, 32, generator=g) < 0.3
    probs = torch.where(flips, 1 - m, m).expand(64, 32) * 0.8 + 0.1
    pooled = majority_vote(probs, 16, g)
    assert (pooled == m).float().mean() > 0.95


def test_js_divergence_bounds():
    p = np.array([1, 2, 3, 4.0])
    assert js_divergence(p, p) < 1e-12
    assert abs(js_divergence(np.array([1, 0.0]), np.array([0, 1.0])) - 1.0) < 1e-9


def test_psnr_ssim_identity():
    x = torch.rand(2, 3, 32, 32)
    assert float(ssim(x, x)) > 0.999
    assert float(psnr(x, (x + 0.1).clamp(0, 1)).mean()) > 15
