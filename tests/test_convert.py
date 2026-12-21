"""Q6: world curve to tau-gauge pieces."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import chain as cn  # noqa: E402
from coilflat import convert as cv  # noqa: E402
from coilflat import multishoot as ms  # noqa: E402
from coilflat import planner as pl  # noqa: E402
import n3_baselines as n3  # noqa: E402
import q3_length as q3  # noqa: E402
import test_q3  # noqa: E402


def _x():
    # the wavy test wire of Q3 at half amplitude (bends up to about 5; the full one sits at 8 and leaves no room)
    x = test_q3._wavy()
    base = np.array([n3.R0 + a * n3.T0 for a in (0.4, 0.8, 1.1, 1.5, 1.9, 2.2)]).ravel()
    x[1:] = base + 0.5 * (x[1:] - base)
    return x


def _curve():
    return q3.curve(_x(), 2000)


def test_pieces_follow_the_curve_with_monotone_tau_and_bounded_slope():
    curve = _curve()
    pieces = cv.curve_to_pieces(curve, first_tangent=n3.T0)
    assert pieces is not None and 1 <= len(pieces) <= 12
    for c, b in pieces:
        d = np.diff(b.taus)
        assert np.all(d > 0) or np.all(d < 0)
        assert np.abs(b.P).max() < 3.0
    fit = cn.chain_points(pieces, per_interval=20)
    gap = np.max(np.min(np.linalg.norm(fit[:, None, :] - curve[None, ::5, :], axis=2), axis=1))
    assert gap < 0.2          # position drifts along a long piece; multiple shooting takes it out
    x0, t0 = cn.world_state(pieces[0][0], pieces[0][1].taus[0], pieces[0][1].P[0], pieces[0][1].dP[0],
                            np.sign(pieces[0][1].taus[-1] - pieces[0][1].taus[0]))
    assert np.allclose(x0, n3.R0, atol=1e-9) and np.allclose(t0, n3.T0, atol=1e-9)      # leaves the junction exactly


def test_restore_makes_the_converted_wire_exact():
    curve = _curve()
    target = q3.field(_x())
    pieces = cv.curve_to_pieces(curve, first_tangent=n3.T0)
    pb = ms.Problem(pieces, target, pl.Limits())
    assert pb.solve(time_limit=20.0)
    out = pb.pieces()
    f = []
    import coilflat as cf
    for m in (300, 600):
        pts = cn.chain_points(out, per_interval=m)
        f.append(cf.segment_field(pts[:-1], pts[1:], K=1.0).sum(axis=0))
    assert np.linalg.norm((4 * f[1] - f[0]) / 3 - target) < 1e-7
    assert abs(cn.chain_length(out) - q3.geometry(curve)[0]) < 0.1 * q3.geometry(curve)[0]
