"""Q5: obstacle environments."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import n3_baselines as n3  # noqa: E402
import q5_clutter as q5  # noqa: E402


def test_environments_are_fixed_and_leave_the_start_clear():
    for level, n in q5.LEVELS.items():
        a, b = q5.make_env(level, 7), q5.make_env(level, 7)
        assert len(a) == n and all(np.allclose(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b))
        start = n3.R0[None, :] + np.linspace(0, 0.4, 9)[:, None] * n3.T0[None, :]
        assert q5.ball_gap(start, a) >= 0.2 - 1e-12


def test_balls_ok_rejects_wire_and_lead_through_a_ball():
    balls = [(np.array([0.0, 0.0, 3.0]), 0.5)]
    clear = np.linspace([1.0, 2.0, 0.0], [1.0, 3.0, 0.0], 50)
    assert q5.balls_ok(clear, balls) == (True, "")
    through = np.linspace([0.0, -1.0, 3.0], [0.0, 1.0, 3.2], 50)
    assert q5.balls_ok(through, balls) == (False, "wire-ball")
    lead_hits = np.linspace([1.0, 0.0, 1.0], [0.0, 0.0, 2.0], 50)      # ends below the ball; the radial lead runs up through it
    assert q5.balls_ok(lead_hits, balls) == (False, "lead-ball")
