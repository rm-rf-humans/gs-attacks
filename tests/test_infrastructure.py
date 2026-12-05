import math

import numpy as np
import pytest
import torch

from glasssplat.data.cameras import camera_from_fov, look_at
from glasssplat.data.splits import PROPOSAL_SPLITS, SceneSplits, heldout_mask
from glasssplat.gaussians.model import GaussianModel
from glasssplat.utils.config import load_config


def test_splits_disjoint_and_heldout_every_eighth():
    with pytest.raises(ValueError):
        SceneSplits(("a",), ("a",), ("b",))
    assert len(PROPOSAL_SPLITS.test) == 4 and len(PROPOSAL_SPLITS.validation) == 2
    mask = heldout_mask(400)
    assert sum(mask) == 50 and mask[0] and mask[8] and not mask[1]


def test_config_base_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("a: 1\nb: {c: 2, d: 3}\n")
    (tmp_path / "child.yaml").write_text("_base_: base.yaml\nb: {c: 5}\n")
    cfg = load_config(tmp_path / "child.yaml", ["b.d=7", "e=[1, 2]", "lr=5e-4", "name=cnn"])
    assert cfg == {"a": 1, "b": {"c": 5, "d": 7}, "e": [1, 2], "lr": 5e-4, "name": "cnn"}


def test_camera_projects_target_to_centre():
    c2w = look_at(np.array([0, -4.0, 1.0]), np.zeros(3), np.array([0, 0, 1.0]))
    cam = camera_from_fov(c2w, 0.69, 64, 64)
    p = cam.viewmat @ np.array([0, 0, 0, 1.0])
    uv = cam.K @ p[:3]
    assert p[2] > 0 and np.allclose(uv[:2] / uv[2], [32, 32], atol=1e-6)


def test_gaussian_model_has_59_floats_and_roundtrips(tmp_path):
    m = GaussianModel.random_in_box(100, 1.0, 3, torch.Generator().manual_seed(0))
    assert m.num_floats_per_gaussian() == 59
    m.save(tmp_path / "g.pt")
    m2 = GaussianModel.load(tmp_path / "g.pt")
    assert all(torch.equal(m.params[k], m2.params[k]) for k in m.params)
    assert len(m.subset(torch.arange(100) < 30)) == 30


@pytest.mark.skipif(not (torch.backends.mps.is_available() or torch.cuda.is_available()), reason="needs GPU")
def test_front_gaussian_gets_gradient_over_saturated_background():
    from glasssplat.gaussians.render import render
    dev = "mps" if torch.backends.mps.is_available() else "cuda"
    bg = GaussianModel.random_in_box(50_000, 1.0, 0, torch.Generator().manual_seed(0))
    front = GaussianModel.from_points(torch.tensor([[0.0, -2.5, 0.0]]), torch.tensor([[0.2, 0.4, 0.6]]),
                                      0.2, 0, init_opacity=0.5)
    m = GaussianModel({k: torch.cat([front.params[k].detach(), bg.params[k].detach()]).to(dev)
                       for k in bg.params}, 0)
    m.params["opacities"].data[1:] = 5.0
    m.params["scales"].data[1:] = math.log(0.15)  # hundreds of splats per ray: T underflows to 0
    cam = camera_from_fov(look_at(np.array([0, -4.0, 0.0]), np.zeros(3), np.array([0, 0, 1.0])), 0.69, 64, 64)
    out = render(m, [cam], clamp="none")
    assert out.alpha[0, 0, 32, 32] > 0.99
    out.image.mean().backward()
    g = m.params["sh0"].grad
    assert torch.isfinite(g).all()
    assert g[0].abs().sum() > 0, "front Gaussian received no gradient (transmittance underflow)"
