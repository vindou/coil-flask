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


def _slsqp_min(S, l, delta, rng, starts=30):
    from scipy.optimize import minimize
    best = np.inf
    for _ in range(starts):
        r = minimize(lambda w: w @ w, rng.normal(size=len(l)) * rng.choice([0.1, 1, 5]), jac=lambda w: 2 * w, method="SLSQP",
                     constraints=[dict(type="eq", fun=lambda w: w @ S @ w + l @ w - delta, jac=lambda w: 2 * S @ w + l)],
                     options=dict(maxiter=500, ftol=1e-14))
        if r.success and abs(r.x @ S @ r.x + l @ r.x - delta) < 1e-8:
            best = min(best, r.fun)
    return best


def test_min_norm_on_quadric_is_global():
    """R1: the secular-equation solution meets the constraint and no start of a
    general optimiser finds a smaller norm."""
    rng = np.random.default_rng(3)
    for trial in range(25):
        n = int(rng.integers(2, 9))
        M = rng.normal(size=(n, n))
        S = 0.5 * (M + M.T)
        l = rng.normal(size=n)
        delta = float(rng.normal() * rng.choice([0.05, 1, 20]))
        w, info = steer.min_norm_on_quadric(S, l, delta)
        assert abs(w @ S @ w + l @ w - delta) < 1e-9 * max(1, abs(delta))
        ref = _slsqp_min(S, l, delta, rng)
        assert w @ w <= ref * (1 + 1e-6) + 1e-12, (trial, w @ w, ref)


def test_min_norm_on_quadric_degenerate():
    """l orthogonal to the extreme eigenvector and delta beyond the finite limit."""
    S = np.diag([2.0, 1.0, -1.0])
    l = np.array([0.0, 1.0, 0.0])
    w, info = steer.min_norm_on_quadric(S, l, 5.0)
    assert info["case"] == "degenerate"
    assert abs(w @ S @ w + l @ w - 5.0) < 1e-12
    rng = np.random.default_rng(0)
    assert w @ w <= _slsqp_min(S, l, 5.0, rng) * (1 + 1e-6)
    # no linear term at all: the answer is along the extreme eigenvector
    w, info = steer.min_norm_on_quadric(S, np.zeros(3), 5.0)
    assert np.allclose(np.abs(w), [np.sqrt(2.5), 0, 0])
    w, info = steer.min_norm_on_quadric(S, np.zeros(3), -3.0)
    assert np.allclose(np.abs(w), [0, 0, np.sqrt(3.0)])
    # a definite form cannot reach the other sign
    assert steer.min_norm_on_quadric(np.eye(2), np.zeros(2), -1.0)[0] is None


def test_joint_steering_exact_and_no_worse():
    """R1: joint steering meets the field (direct Biot-Savart), the end states,
    and never costs more than the two-stage solve; it solves the review's crash case."""
    br, info = steer.connect_joint(np.linspace(0.2, 0.6, 8), [0, 0], [0, 0], [0.1, 0, 0.1])
    assert info["ok"] and np.linalg.norm(_bs(br) - [0.1, 0, 0.1]) < 1e-6
    rng = np.random.default_rng(5)
    for trial in range(20):
        kn = np.linspace(0.3, 0.3 + rng.uniform(0.2, 0.6), 8)
        if trial % 2:
            kn = kn[::-1].copy()
        P0, dP0 = rng.normal(size=2) * 0.3, rng.normal(size=2)
        field = rng.normal(size=3) * 0.2
        fixed = trial % 4 < 2
        P1, dP1 = (rng.normal(size=2) * 0.3, rng.normal(size=2)) if fixed else (None, None)
        bj, ij = steer.connect_joint(kn, P0, dP0, field, P1=P1, dP1=dP1)
        bs, is_ = steer.connect(kn, P0, dP0, field, P1=P1, dP1=dP1)
        assert ij["ok"]
        assert np.allclose(bj.P[0], P0) and np.allclose(bj.dP[0], dP0)
        if fixed:
            assert np.allclose(bj.P[-1], P1) and np.allclose(bj.dP[-1], dP1)
        if is_["ok"]:
            assert ij["cost"] <= is_["cost"][-1] * (1 + 1e-9)
        if trial < 6:
            assert np.linalg.norm(_bs(bj) - field) < 1e-5 * max(1, np.abs(bj.P).max() ** 2)


def test_reweighted_steering_stays_exact_and_weighted_matrix():
    """R2: every round of reweighted steering is a joint solve, so the field and
    the end states stay exact; a constant weight reproduces the plain matrix."""
    kn = np.linspace(0.3, 0.7, 8)
    H0 = steer.smooth_matrix(kn)
    assert np.allclose(steer.smooth_matrix(kn, weight=lambda t: 3.0 * np.ones_like(t)), 3.0 * H0)
    assert np.allclose(steer.smooth_matrix(kn, weight=lambda t: np.abs(t) ** 2), steer.smooth_matrix(kn, power=2.0))
    P0, dP0, P1, dP1 = np.array([0.1, 0.2]), np.array([0.4, -0.3]), np.array([0.3, 0.1]), np.array([0.2, 0.5])
    field = np.array([0.15, -0.1, 0.2])
    outs = steer.connect_reweighted(kn, P0, dP0, field, P1=P1, dP1=dP1, rounds=3, peak=1.0)
    assert len(outs) == 4
    for br, info in outs:
        assert info["ok"]
        assert np.allclose(br.P[0], P0) and np.allclose(br.dP[-1], dP1)
        assert np.linalg.norm(br.field(1.0) - field) < 1e-10
    assert np.linalg.norm(_bs(outs[-1][0]) - field) < 1e-6


def test_connect_world_between_world_states():
    """R3: a connection between two world states with a prescribed world field,
    found over several charts; field by direct Biot-Savart in world coordinates."""
    from coilflat import planner as pl
    import r0_bench as rb
    probs = rb.problems(12)
    rng = np.random.default_rng(0)
    found = 0
    for pr in probs:
        truth = pl.TauBranch(pr["taus"], pr["P"], pr["dP"])
        rd = truth.wire(np.array([pr["taus"][0], pr["taus"][-1]]), order=1)
        s = np.sign(pr["taus"][-1] - pr["taus"][0])
        x0, x1 = rd[0, :, 0], rd[1, :, 0]
        t0, t1 = s * rd[0, :, 1] / np.linalg.norm(rd[0, :, 1]), s * rd[1, :, 1] / np.linalg.norm(rd[1, :, 1])
        field = pr["f0"] + 0.05 * pr["direction"]
        ch, br, info = steer.connect_world(x0, t0, x1, t1, field, rb.LIM, rng)
        if br is None:
            continue
        found += 1
        f = []
        for m in (300, 600):
            pts = ch.to_world(br.wire(br.sample_taus(m), order=0)[:, :, 0])
            f.append(cf.segment_field(pts[:-1], pts[1:], K=1.0).sum(axis=0))
        assert np.linalg.norm((4 * f[1] - f[0]) / 3 - field) < 1e-8
        assert np.allclose(pts[0], x0, atol=1e-9) and np.allclose(pts[-1], x1, atol=1e-9)
        assert br.limits_ok(rb.LIM, per_interval=200)
    assert found >= 8


def test_planner_with_reweighted_steering():
    """R3: the chained planner with the reweighted finishing edge solves a target exactly."""
    from coilflat import chain as cn
    import p1_chain as p1
    target = np.array([0.25, -0.1, 0.2])
    pieces, st = p1.solve(target, seed=1, total_time=10.0, par=cn.ChainParams(steer=True, steer_mode="reweighted"))
    assert pieces is not None
    v = p1.verify(pieces, target)
    assert v["error_extrap"] < 1e-7 and v["max_curvature"] <= 10.0


def test_radial_end_is_a_linear_condition():
    """R4: end slope P' = 0 with tau falling gives a wire whose last tangent is radial and
    outward, so the radial lead continues it without a bend; the field stays exact."""
    kn = np.linspace(0.5, 0.3, 8)
    P0, dP0 = np.array([0.2, -0.1]), np.array([0.8, 0.5])
    field = np.array([0.1, -0.05, 0.08])
    br, info = steer.connect_joint(kn, P0, dP0, field, dP1=np.zeros(2))
    assert info["ok"] and np.allclose(br.dP[-1], 0.0) and np.allclose(br.P[0], P0)
    rd = br.wire(br.taus[-1:], order=1)
    x, t = rd[0, :, 0], -rd[0, :, 1]                       # tau falls along the wire
    assert np.linalg.norm(np.cross(t / np.linalg.norm(t), x / np.linalg.norm(x))) < 1e-9 and t @ x > 0
    assert np.linalg.norm(_bs(br) - field) < 1e-6


def test_planner_radial_finish():
    from coilflat import chain as cn
    import p1_chain as p1
    target = np.array([0.25, -0.1, 0.2])
    pieces, st = p1.solve(target, seed=1, total_time=10.0, par=cn.ChainParams(steer=True, steer_mode="reweighted", finish="radial",
                                                                             shoot_fallback=False))
    assert pieces is not None
    c, b = pieces[-1]
    x, t = cn.world_state(c, b.taus[-1], b.P[-1], b.dP[-1], np.sign(b.taus[-1] - b.taus[0]))
    assert t @ x / np.linalg.norm(x) > 1 - 1e-9
    assert p1.verify(pieces, target)["error_extrap"] < 1e-7
