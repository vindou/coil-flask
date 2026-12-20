import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import coilflat as cf  # noqa: E402
from coilflat import planner as pl  # noqa: E402


def random_branch(rng, n=6):
    taus = 0.3 + np.cumsum(np.concatenate([[0.0], rng.uniform(0.04, 0.1, size=n)]))
    P = np.cumsum(0.08 * rng.normal(size=(n + 1, 2)), axis=0) + np.array([0.6, 0.1])
    dP = np.gradient(P, taus, axis=0)
    return pl.TauBranch(taus, P, dP)


def polyline_field(br, n):
    pts = br.wire(br.sample_taus(n), order=0)[:, :, 0]
    return cf.segment_field(pts[:-1], pts[1:]).sum(axis=0)


def test_branch_field_matches_biot_savart():
    rng = np.random.default_rng(0)
    for _ in range(5):
        br = random_branch(rng)
        f1, f2 = polyline_field(br, 400), polyline_field(br, 800)
        extrap = (4 * f2 - f1) / 3
        assert np.allclose(extrap, br.field(), atol=1e-9)
        # length against the polyline
        pts = br.wire(br.sample_taus(800), order=0)[:, :, 0]
        L = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        assert abs(L - br.axial_and_length()[1]) < 1e-5 * L


def test_finalisers_hit_the_field_exactly():
    rng = np.random.default_rng(1)
    loose = pl.Limits(R_min=0.0, R_max=1e9, kappa_max=1e9)
    done = 0
    for _ in range(6):
        br = random_branch(rng)
        target = br.field() + np.array([0.01, -0.008, 0.005])
        c = pl.correct_transverse(br, target[:2])
        assert np.allclose(c.transverse_field(), target[:2], atol=1e-12)
        assert np.allclose(c.P[[0, -1]], br.P[[0, -1]]) and np.allclose(c.dP[[0, -1]], br.dP[[0, -1]])
        out = pl.finalise_modes(br, target, loose)
        if out is None:
            continue
        done += 1
        assert np.allclose(out.field(), target, atol=1e-9)
        f1, f2 = polyline_field(out, 400), polyline_field(out, 800)
        assert np.allclose((4 * f2 - f1) / 3, target, atol=1e-8)
        assert np.allclose(out.P[[0, -1]], br.P[[0, -1]])
    assert done >= 4


def test_planner_solves_natural_target():
    """Tree planner on the M6 task, a target near the segment's natural field."""
    import n1_planner as n1
    tgt = np.array([-0.08, -0.33, 0.10])
    br, st = n1.solve(tgt, seed=0, total_time=40.0)
    assert br is not None, st
    out = n1.verify(br, tgt, n=2000)
    assert out["total_error_extrap"] < 1e-8
    assert out["junction_gap"] < 1e-12 and out["junction_tangent_angle_deg"] < 1e-5
    assert out["max_curvature"] <= 10.0 and out["R_range"][0] >= 0.5


def test_clearance_tests_agree_with_all_pairs():
    """The planner's cheap clearance test against the M7 all-pairs check, on
    branches of the kind the planner produces."""
    import m6_gluing as m6
    import m7_selfint as m7
    import n5_clearance as n5
    rng = np.random.default_rng(3)
    clr = n5.make_clearance()
    agree = 0
    for k in range(12):
        tau0, P0, dP0 = m6.junction_state()
        taus = tau0 + np.linspace(0, rng.uniform(0.2, 0.7), 9)
        u = (taus - tau0) / (taus[-1] - tau0)
        ang = rng.uniform(-4, 4) * u ** 2
        rho = P0[0] + (taus - tau0) * dP0[0] * (1 - u) ** 2 + (rng.uniform(0.1, 0.7) - P0[0]) * u ** 2
        P = rho[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=1)
        dP = np.gradient(P, taus, axis=0)
        dP[0] = dP0
        br = pl.TauBranch(taus, P, dP)
        full, _, _ = n5.all_pairs(br)
        fast, _, _ = clr.branch_ok(br)
        assert not (fast and not full)          # never accepts what all-pairs rejects
        agree += (full == fast)
    assert agree >= 10


def test_distance_certificate_is_sound():
    """Bernstein bounds on the distance from A hold on random branches."""
    import n7_robustness as n7
    rng = np.random.default_rng(5)
    for _ in range(20):
        br = random_branch(rng)
        R = np.linalg.norm(br.wire(br.sample_taus(400), order=0)[:, :, 0], axis=1)
        for s in (0, 1):
            lo, hi = n7.distance_certificate(br, s)
            assert lo <= R.min() + 1e-12 and hi >= R.max() - 1e-12
        lo0, _ = n7.distance_certificate(br, 0)
        assert lo0 > 0.8 * R.min()
