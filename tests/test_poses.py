def test_jitter_cameras_bounds():
    import numpy as np
    from glasssplat.data.cameras import camera_from_fov
    from glasssplat.eval.poses import jitter_cameras
    c2w = np.eye(4); c2w[:3, 3] = [0, 0, 4]
    cams = [camera_from_fov(c2w, 0.7, 64, 64, "a")] * 50
    same = jitter_cameras(cams, np.random.default_rng(0), 0.0, 0.0, 1.0)
    assert all(np.allclose(c.c2w, c2w) for c in same)
    out = jitter_cameras(cams, np.random.default_rng(0), 5.0, 0.1, 2.0)
    for c in out:
        cos = (np.trace(c.c2w[:3, :3].T @ c2w[:3, :3]) - 1) / 2
        assert np.degrees(np.arccos(np.clip(cos, -1, 1))) <= 5.0 + 1e-6
        assert np.abs(c.c2w[:3, 3] - c2w[:3, 3]).max() <= 0.2 + 1e-9


def test_random_translate_zero_is_identity_and_shift_moves_content():
    import numpy as np
    import torch
    from glasssplat.watermark.embed import random_translate
    x = torch.zeros(1, 3, 32, 32); x[..., 10:20, 10:20] = 1.0
    assert torch.allclose(random_translate(x, 1e-9, np.random.default_rng(0)), x, atol=1e-5)
    y = random_translate(x, 6.0, np.random.default_rng(1))
    assert not torch.allclose(y, x, atol=1e-3) and abs(float(y.sum() - x.sum())) < 5.0
