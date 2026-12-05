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
