import numpy as np

from roady.dubins import dubins_length, dubins_path


def test_paths_end_at_goal():
    rng = np.random.default_rng(0)
    for _ in range(500):
        start, goal = rng.uniform(-30, 30, 3), rng.uniform(-30, 30, 3)
        poses, arc, length = dubins_path(start, goal, radius=6.0, step=0.5)
        assert np.allclose(poses[-1, :2], goal[:2], atol=1e-6)
        assert abs((poses[-1, 2] - goal[2] + np.pi) % (2 * np.pi) - np.pi) < 1e-6
        assert np.isclose(arc[-1], length)
        assert np.isclose(dubins_length(start, goal, 6.0), length)


def test_straight_line():
    poses, _, length = dubins_path([0, 0, 0], [20, 0, 0], radius=10.0)
    assert np.isclose(length, 20.0)
    assert np.allclose(poses[:, 1], 0.0)


def test_curvature_bounded():
    poses, arc, _ = dubins_path([0, 0, 0], [5, 12, np.pi], radius=4.0, step=0.1)
    dyaw = np.abs(np.diff(np.unwrap(poses[:, 2])))
    assert np.all(dyaw / np.diff(arc) <= 1 / 4.0 + 1e-6)
