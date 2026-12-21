"""Q4: certified geometry."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import coilflat as cf  # noqa: E402
from coilflat import certify as ce  # noqa: E402
from coilflat import planner as pl  # noqa: E402
import m6_gluing as m6  # noqa: E402


def _branch(rng):
    tau0, P0, dP0 = m6.junction_state()
    n = int(rng.integers(3, 6))
    taus = tau0 * np.cumprod(np.concatenate([[1.0], rng.uniform(1.1, 1.35, n - 1)]))
    P = np.array(P0) + np.cumsum(rng.normal(0, 0.12, (n, 2)), axis=0)
    return pl.TauBranch(taus, P, rng.normal(0, 0.8, (n, 2)))


def test_cubic_enclosures_contain_the_cubic():
    rng = np.random.default_rng(0)
    f0, f1, m0, m1 = rng.normal(size=4)
    a, b = np.array([0.0, 0.2, 0.55]), np.array([0.2, 0.55, 1.0])
    E, E1, E2 = ce.cubic_enclosures(f0, f1, m0, m1, a, b)
    c2, c3 = -3 * f0 + 3 * f1 - 2 * m0 - m1, 2 * f0 - 2 * f1 + m0 + m1
    for k in range(3):
        u = np.linspace(a[k], b[k], 200)
        f = ((c3 * u + c2) * u + m0) * u + f0
        d = (3 * c3 * u + 2 * c2) * u + m0
        s = 6 * c3 * u + 2 * c2
        for val, enc in ((f, E), (d, E1), (s, E2)):
            assert enc[0][k] - 1e-12 <= val.min() and val.max() <= enc[1][k] + 1e-12


def test_bounds_enclose_dense_samples_of_a_tau_piece():
    rng = np.random.default_rng(1)
    for _ in range(10):
        br = _branch(rng)
        sp = ce.TauSpans(br)
        seg = np.repeat(np.arange(sp.n), 16)
        a = np.tile(np.arange(16) / 16, sp.n)
        R_lo, R_hi, kap, s_lo, s_hi = sp.bounds(seg, a, a + 1 / 16)
        for i in range(len(seg)):
            u = np.linspace(a[i], a[i] + 1 / 16, 40)[:-1]         # the knot itself belongs to the next span (curvature jumps there)
            R, k, _ = sp.point(np.full(39, seg[i]), u)
            assert R_lo[i] <= R.min() + 1e-12 and R.max() <= R_hi[i] + 1e-12
            assert k.max() <= kap[i] * (1 + 1e-12)


def test_certificate_agrees_with_very_dense_sampling():
    rng = np.random.default_rng(2)
    seen = set()
    for _ in range(60):
        br = _branch(rng)
        g = br.geometry_summary(per_interval=4000)
        lim = pl.Limits()
        truth = g[0] >= lim.R_min and g[1] <= lim.R_max and g[2] <= lim.kappa_max
        if abs(g[2] - lim.kappa_max) < 1e-3:
            continue
        c = ce.certify_limits(ce.TauSpans(br), lim.R_min, lim.R_max, lim.kappa_max)
        assert c["status"] == ("pass" if truth else "fail")
        if truth:
            assert g[2] <= c["kappa_bound"] <= lim.kappa_max * (1 + 1e-9)
        seen.add(truth)
    assert seen == {True, False}


def test_catches_a_violation_between_samples():
    # a world curve with a sharp bend confined to 0.2% of one span
    t = np.linspace(0, 1, 5)
    X = np.stack([2 + t, 0 * t, 1 + 0 * t], axis=1)
    M = np.tile([0.25, 0.0, 0.0], (4, 1))
    sp = ce.WorldSpans(X[:-1], X[1:], M, M.copy())
    assert ce.certify_limits(sp, 0.5, 8.0, 10.0)["status"] == "pass"       # a straight line
    M1 = M.copy(); M1[1] = [0.25, 0.9, 0.0]                                 # a kink in slope data: tight bend inside span 1
    M0 = M.copy(); M0[2] = [0.25, 0.9, 0.0]
    bent = ce.WorldSpans(X[:-1], X[1:], M0, M1)
    u = np.linspace(0, 1, 7)                                                # a coarse sampled check
    coarse = max(bent.point(np.full(7, s), u)[1].max() for s in range(4))
    fine = max(bent.point(np.full(20001, s), np.linspace(0, 1, 20001))[1].max() for s in range(4))
    c = ce.certify_limits(bent, 0.5, 8.0, 0.5 * (coarse + fine))
    assert coarse < fine and c["status"] == "fail"


def test_fillet_ends_radial_with_the_stated_radius_and_field():
    rng = np.random.default_rng(3)
    for _ in range(20):
        end = rng.normal(size=3); end *= rng.uniform(0.8, 2.5) / np.linalg.norm(end)
        t = rng.normal(size=3); t /= np.linalg.norm(t)
        f = ce.fillet_lead(end, t, rho=0.125)
        arc = f["arc_points"]
        assert np.allclose(arc[0], end)
        d0 = arc[1] - arc[0]
        assert np.linalg.norm(d0 / np.linalg.norm(d0) - t) < 0.05           # leaves along the wire's tangent
        d1 = arc[-1] - arc[-2]; d1 /= np.linalg.norm(d1)
        e = arc[-1] / np.linalg.norm(arc[-1])
        assert np.linalg.norm(d1 - e) < 0.05                                # arrives radial and outward
        seg = np.diff(arc, axis=0); ln = np.linalg.norm(seg, axis=1); dd = seg / ln[:, None]
        ang = np.arccos(np.clip(np.sum(dd[:-1] * dd[1:], axis=1), -1, 1))
        assert abs(np.median(ang / (0.5 * (ln[:-1] + ln[1:]))) - 8.0) < 0.1  # curvature 1 / rho
        whole = f["points"]
        direct = cf.segment_field(whole[:-1], whole[1:], K=1.0).sum(axis=0)
        assert np.linalg.norm(direct - f["field"]) < 2e-4 * max(1.0, np.linalg.norm(f["field"]) * 100)


def test_clearance_certificate_on_simple_wires():
    # a straight wire far from everything passes; one grazing the loop fails
    def line(p, q, n=60):
        X = np.linspace(p, q, n + 1)
        M = np.tile((np.asarray(q) - np.asarray(p)) / n, (n, 1))
        return ce.WorldSpans(X[:-1], X[1:], M, M.copy())
    ok = ce.certify_clearance_refined([line([0.0, 1.0, 3.0], [0.0, 3.0, 3.0])])
    assert ok["status"] == "pass"
    bad = ce.certify_clearance_refined([line([2.0, 1.0, 0.0], [2.0, -1.0, 0.0])])    # crosses the loop at (2, 0, 0)
    assert bad["status"] == "fail" and bad["why"] == "wire-loop"
