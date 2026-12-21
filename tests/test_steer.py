"""Q1: linear steering."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import coilflat as cf  # noqa: E402
from coilflat import axial as ax  # noqa: E402
from coilflat import steer  # noqa: E402
import m6_gluing as m6  # noqa: E402


def _bs(br):
    f = []
    for m in (300, 600):
        pts = br.wire(br.sample_taus(m), order=0)[:, :, 0]
        f.append(cf.segment_field(pts[:-1], pts[1:], K=1.0).sum(axis=0))
    return (4 * f[1] - f[0]) / 3


def test_free_end_connection_has_the_field_and_the_start_state():
    tau0, P0, dP0 = m6.junction_state()
    for sign in (1.0, -1.0):
        taus = np.linspace(tau0, tau0 * (1.7 if sign > 0 else 0.6), 7)
        field = np.array([0.04, -0.03, 0.05])
        br, info = steer.connect(taus, P0, dP0, field)
        assert info["residual"] < 1e-11
        assert np.linalg.norm(_bs(br) - field) < 1e-8
        assert np.allclose(br.P[0], P0) and np.allclose(br.dP[0], dP0)


def test_fixed_end_connection_meets_both_states():
    tau0, P0, dP0 = m6.junction_state()
    taus = np.linspace(tau0, 1.8 * tau0, 8)
    P1, dP1 = np.array([0.3, 0.4]), np.array([-0.5, 0.2])
    field = np.array([0.1, 0.0, -0.05])
    br, info = steer.connect(taus, P0, dP0, field, P1=P1, dP1=dP1)
    assert info["residual"] < 1e-10
    assert np.allclose(br.P[-1], P1) and np.allclose(br.dP[-1], dP1)
    assert np.linalg.norm(_bs(br) - field) < 1e-7


def test_alternating_rounds_keep_the_field_and_do_not_raise_the_cost():
    tau0, P0, dP0 = m6.junction_state()
    br, info = steer.connect(np.linspace(tau0, 1.6 * tau0, 6), P0, dP0, [0.1, 0.15, 0.08], rounds=5)
    assert info["residual"] < 1e-10
    assert all(b <= a * (1 + 1e-9) for a, b in zip(info["cost"][:-1], info["cost"][1:]))


def test_constant_q_makes_the_two_conditions_on_p_dependent():
    taus = np.linspace(0.2, 0.5, 6)
    n = len(taus)
    Q = np.concatenate([np.full(n, 0.7), np.zeros(n)])           # q identically 0.7
    row_z, row_x = ax.axial_matrix(taus).T @ Q, steer.transverse_row(taus)
    assert np.linalg.norm(row_z + 0.7 * row_x) < 1e-12           # b_z = -q0 * b_x: no independent control


def test_smooth_matrix_is_the_integral_of_the_second_derivative_squared():
    taus = np.array([0.2, 0.3, 0.55])
    H = steer.smooth_matrix(taus)
    F = np.concatenate([taus ** 2, 2 * taus])                    # f = tau^2, f'' = 2
    assert abs(F @ H @ F - 4 * (taus[-1] - taus[0])) < 1e-10


def test_planner_with_steering_edges_solves_and_verifies():
    import p1_chain as p1
    from coilflat import chain as cn
    target = np.array([0.10, 0.15, 0.08])                         # the Phase 1 failure case
    pieces, st = p1.solve(target, seed=3, total_time=20.0, par=cn.ChainParams(steer=True, shoot_fallback=False))
    assert pieces is not None and st["finished_by"] in ("steer", "steer-root")
    v = p1.verify(pieces, target)
    assert v["error_extrap"] < 1e-7 and v["max_curvature"] <= 10.0 and v["R_min"] >= 0.5
    for c, b in pieces:                                           # the steering stretch joins with value and slope
        assert np.all(np.diff(b.taus) > 0) or np.all(np.diff(b.taus) < 0)


def test_zero_axial_row_reports_failure():
    """R0: q identically zero leaves p no hold on b_z; that is a reported
    failure, not an exception (the review's crash case)."""
    br, info = steer.connect(np.linspace(0.2, 0.6, 8), [0, 0], [0, 0], [0.1, 0, 0.1])
    assert not info["ok"] and "axial" in info["reason"]
    assert np.all(np.isfinite(br.P))
    f = br.field(1.0)
    assert abs(f[0] - 0.1) < 1e-10 and abs(f[1]) < 1e-10      # the transverse conditions still hold
    br, info = steer.connect(np.linspace(0.2, 0.6, 8), [0, 0], [0, 0], [0.1, 0, 0.0])
    assert info["ok"]                                          # the same case with nothing asked of b_z
