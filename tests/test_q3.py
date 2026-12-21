"""Q3: shortening of the gradient method's spline wires."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import n3_baselines as n3  # noqa: E402
import q3_length as q3  # noqa: E402


def _wavy():
    # a wire leaving the junction tangentially and wandering: longer than it needs to be
    ctrl = [n3.R0 + 0.4 * n3.T0 + np.array([0.0, 0.25, 0.0]), n3.R0 + 0.8 * n3.T0 + np.array([0.1, -0.2, 0.2]),
            n3.R0 + 1.1 * n3.T0 + np.array([0.0, 0.3, 0.1]), n3.R0 + 1.5 * n3.T0 + np.array([-0.1, 0.0, 0.3]),
            n3.R0 + 1.9 * n3.T0 + np.array([0.0, 0.2, 0.2]), n3.R0 + 2.2 * n3.T0 + np.array([0.1, 0.1, 0.4])]
    return np.concatenate([[0.25], np.array(ctrl).ravel()])


def test_fit_follows_the_curve_more_closely_with_more_control_points():
    x = _wavy()
    pts = q3.curve(x, 400)

    def gap(n_ctrl):                       # largest distance from the wire to the fitted curve
        fit = q3.curve(q3.fit_spline(pts, n_ctrl), 2000)
        return max(np.min(np.linalg.norm(fit - p, axis=1)) for p in pts)

    assert gap(20) < 0.01 and gap(20) < gap(10) < 0.06


def test_shorten_spline_keeps_the_field_and_the_limits():
    x = _wavy()
    target = q3.field(x)
    accept = lambda p: n3.limits_ok(p)  # noqa: E731
    info = {}
    y = q3.shorten_spline(q3.curve(x, 400), target, accept, time_limit=15.0, rounds=4, info=info)
    assert y is not None and info["kept"] >= 1
    v = q3.verify_spline(y, target)
    assert v["length"] < 0.98 * info["length_start"]
    assert v["error_extrap"] < 1e-6 and v["max_curvature"] <= 10.0 and v["R_min"] >= 0.5
