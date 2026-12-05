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


def test_graphdeco_ply_roundtrip(tmp_path):
    from glasssplat.gaussians.model import GaussianModel
    from glasssplat.gaussians.ply import load_graphdeco_ply, save_graphdeco_ply
    g = torch.Generator().manual_seed(0)
    m = GaussianModel.random_in_box(50, 1.0, 3, g)
    m.params["shN"].data = torch.randn(50, 15, 3, generator=g)
    save_graphdeco_ply(m, tmp_path / "s.ply")
    m2 = load_graphdeco_ply(tmp_path / "s.ply")
    assert m2.sh_degree == 3
    for k in m.params:
        assert torch.allclose(m.params[k], m2.params[k]), k


def test_mipnerf360_loader_reads_colmap_and_converts_axes(tmp_path):
    import struct

    from PIL import Image

    from glasssplat.data.mipnerf360 import load_mipnerf360
    scene = tmp_path / "toy"
    (scene / "sparse" / "0").mkdir(parents=True); (scene / "images").mkdir()
    W0, H0 = 64, 48
    with open(scene / "sparse" / "0" / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1) + struct.pack("<iiQQ", 1, 1, 2 * W0, 2 * H0) + struct.pack("<4d", 100, 110, 64, 48))
    centres = []
    with open(scene / "sparse" / "0" / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", 9))
        for i in range(9):
            c = np.array([i * 0.1, 1.0, -2.0]); centres.append(c)
            t = -c
            f.write(struct.pack("<idddddddi", i + 1, 1, 0, 0, 0, *t, 1) + f"img{i:02d}.png".encode() + b"\x00"
                    + struct.pack("<Q", 0))
            Image.fromarray(np.full((H0, W0, 3), 20 * i, np.uint8)).save(scene / "images" / f"img{i:02d}.png")
    data = load_mipnerf360(tmp_path, "toy", downscale=2)
    assert data.images.shape == (9, H0 // 2, W0 // 2, 3)
    assert data.heldout == [True] + [False] * 7 + [True]
    cam = data.cameras[3]
    assert np.allclose(cam.center, centres[3])
    assert np.isclose(cam.fx, 100 * (W0 / 2) / (2 * W0)) and cam.width == W0 // 2
    assert np.allclose(-cam.c2w[:3, 2], [0, 0, 1])
    assert np.allclose(cam.viewmat[:3, :3], np.eye(3))
