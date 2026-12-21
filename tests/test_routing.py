"""R5: routing environments and the certified obstacle check."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import certify as ce  # noqa: E402
from coilflat import routing as rt  # noqa: E402


def _true_shell_distance(x, axes, alpha, rng, n=200000):
    """Brute force: nearest of many random points of the solid."""
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    keep = np.all(np.arccos(np.clip(u @ axes.T, -1, 1)) >= alpha, axis=1)
    pts = u[keep] * rng.uniform(rt.R_IN, rt.R_OUT, size=keep.sum())[:, None]
    return np.array([np.linalg.norm(pts - p, axis=1).min() for p in x])


def test_shell_distance_is_a_lower_bound_and_zero_inside():
    rng = np.random.default_rng(0)
    for level in (1, 2, 3):
        task = rt.make_task(level, 7)
        dist = task["obstacles"][0]
        x = rng.normal(size=(60, 3))
        x *= rng.uniform(1.6, 3.2, size=60)[:, None] / np.linalg.norm(x, axis=1)[:, None]
        d = dist(x)
        true = _true_shell_distance(x, task["axes"], task["alpha"], rng)
        assert np.all(d <= true + 1e-9)                       # never more than the true distance (brute force overestimates it)
        r = np.linalg.norm(x, axis=1)
        inside = (r >= rt.R_IN) & (r <= rt.R_OUT) & np.all(np.arccos(np.clip(x @ task["axes"].T / r[:, None], -1, 1)) >= task["alpha"], axis=1)
        assert np.all(d[inside] == 0.0) and np.all(d[~inside] > 0.0)
        # the axis of a hole passes through the shell with room to spare
        ray = np.linspace(1.5, 3.5, 200)[:, None] * task["axes"][0][None, :]
        assert dist(ray).min() > 0.3


def test_tasks_are_reproducible_and_wall_clears_the_loop():
    a, b = rt.make_task(4, 12), rt.make_task(4, 12)
    assert np.allclose(a["axes"], b["axes"]) and np.allclose(a["balls"], b["balls"])
    c, r = a["balls"][:, :3], a["balls"][:, 3]
    assert np.all(np.sqrt((np.hypot(c[:, 0], c[:, 2]) - 2.0) ** 2 + c[:, 1] ** 2) >= r + 0.15)
    assert abs(np.linalg.norm(a["terminal"][0]) - rt.R_TERMINAL) < 1e-12


def test_certify_obstacles_on_straight_wires():
    task = rt.make_task(2, 3)
    dist = rt.obstacle_distance(task)
    ax = task["axes"][0]

    def straight(p, q):
        return [ce.WorldSpans(np.array([p]), np.array([q]), np.array([q - p]), np.array([q - p]))]

    good = ce.certify_obstacles(straight(1.6 * ax, 3.0 * ax), dist, tail=rt.lead_points(3.0 * ax), tail_step=0.01)
    assert good["status"] == "pass" and good["margin"] >= 0.10
    other = np.cross(ax, [0.3, 0.5, 0.8])
    other /= np.linalg.norm(other)                            # a direction 90 degrees from the hole: through the solid shell
    if np.all(np.arccos(np.clip(task["axes"] @ other, -1, 1)) > task["alpha"] + 0.1):
        bad = ce.certify_obstacles(straight(1.6 * other, 3.0 * other), dist)
        assert bad["status"] == "fail"
