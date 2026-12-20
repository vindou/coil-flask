import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import coilflat as cf  # noqa: E402
from coilflat.testwires import TrigWire  # noqa: E402


def regular_points(wire, n=60, margin=0.05):
    """Sample points where the field curve is comfortably regular."""
    s = np.linspace(0.1, 6.1, n)
    rd = wire.derivs(s, 5)
    bd = cf.field_jet_from_wire(rd)
    v, kappa, tau = cf.frenet(bd)
    # dimensionless regularity measure: curvature of b times its speed scale
    c = np.linalg.norm(np.cross(bd[..., 0], bd[..., 1]), axis=-1)
    reg = c / (v * np.linalg.norm(bd[..., 1], axis=-1))
    return s[reg > margin]


def test_series_against_sympy():
    import sympy as sp
    s = sp.symbols("s")
    f = 2 + sp.sin(s) + s ** 2
    g = sp.exp(-s) + 3
    expr = f * g ** sp.Rational(-3, 2)
    P = 5
    fa = np.array([float(sp.diff(f, s, k).subs(s, 0.3) / sp.factorial(k)) for k in range(P + 1)])
    ga = np.array([float(sp.diff(g, s, k).subs(s, 0.3) / sp.factorial(k)) for k in range(P + 1)])
    ref = np.array([float(sp.diff(expr, s, k).subs(s, 0.3) / sp.factorial(k)) for k in range(P + 1)])
    got = cf.series.mul(fa, cf.series.power(ga, -1.5))
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-14)


def test_roundtrip_exact_jets():
    """wire -> (b', b'', b''') -> wire, plus r' and r'', on random wires."""
    rng = np.random.default_rng(0)
    worst = np.zeros(3)
    total = 0
    for _ in range(25):
        w = TrigWire(rng)
        s = regular_points(w)
        if len(s) == 0:
            continue
        rd = w.derivs(s, 5)
        bd = cf.field_jet_from_wire(rd)          # b^(1..5)
        eps = cf.branch_sign(rd[..., 0], bd)
        rec = cf.wire_jet_from_field(bd, eps=eps)  # r^(0..2)
        scale = np.linalg.norm(rd[..., :3], axis=1).max(axis=0)
        err = np.abs(rec - rd[..., :3]).max(axis=(0, 1)) / scale
        worst = np.maximum(worst, err)
        total += len(s)
        v, kappa, tau = cf.frenet(bd)
        assert np.all(tau > 0)
        assert np.allclose(tau, np.linalg.norm(rd[..., 0], axis=-1), rtol=1e-9)
    print(f"exact-jet round trip: {total} points, worst rel err r, r', r'': {worst}")
    assert total > 500
    # r is recovered to rounding; r' and r'' are limited by the conditioning of
    # the map (a 1e-15 relative input perturbation moves r'' by ~1e-7).
    assert worst[0] < 1e-10 and worst[1] < 1e-8 and worst[2] < 1e-6


def test_dynamics_against_straight_segments():
    """Quadrature of b' agrees with exact fields of a fine polyline."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        w = TrigWire(rng)
        b = cf.accumulate_field(w, np.linspace(0, 6, 61))[-1]
        errs = []
        for n in (2000, 4000):
            p = w.derivs(np.linspace(0, 6, n + 1), 0)[:, :, 0]
            errs.append(np.linalg.norm(cf.segment_field(p[:-1], p[1:]).sum(axis=0) - b))
        # polyline error is O(h^2) in absolute terms: small, and it quarters
        assert errs[1] < 1e-6
        assert 3.5 < errs[0] / errs[1] < 4.5


def test_roundtrip_through_quadrature():
    """wire -> b(s) by Biot-Savart quadrature -> spectral derivatives -> wire."""
    from numpy.polynomial import chebyshev as C
    rng = np.random.default_rng(2)
    worst = 0.0
    done = 0
    for _ in range(40):
        w = TrigWire(rng)
        s_reg = regular_points(w, n=200)
        # need a window [s0, s0+0.8] that is regular throughout
        ok = [s0 for s0 in np.arange(0.2, 5.0, 0.2)
              if np.sum((s_reg > s0) & (s_reg < s0 + 0.8)) >= 26]
        if not ok:
            continue
        s0, s1 = ok[0], ok[0] + 0.8
        N = 28
        nodes = np.sort(0.5 * (s0 + s1) + 0.5 * (s1 - s0) * np.cos(np.pi * (np.arange(N) + 0.5) / N))
        b = cf.accumulate_field(w, np.concatenate([[s0], nodes]), order=30)[1:]
        x = (2 * nodes - s0 - s1) / (s1 - s0)
        sm = np.linspace(s0 + 0.25, s1 - 0.25, 7)
        xm = (2 * sm - s0 - s1) / (s1 - s0)
        bd = np.zeros((len(sm), 3, 3))
        for comp in range(3):
            c = C.chebfit(x, b[:, comp], N - 1)
            for j in range(3):
                bd[:, comp, j] = C.chebval(xm, C.chebder(c, j + 1)) * (2 / (s1 - s0)) ** (j + 1)
        r_true = w.derivs(sm, 0)[:, :, 0]
        eps = cf.branch_sign(r_true, bd)
        rec = cf.wire_jet_from_field(bd, eps=eps)[:, :, 0]
        err = np.linalg.norm(rec - r_true, axis=-1).max() / np.linalg.norm(r_true, axis=-1).max()
        worst = max(worst, err)
        done += 1
    print(f"quadrature round trip: {done} wires, worst rel err {worst:.2e}")
    assert done >= 10
    assert worst < 1e-5


def test_length_formula():
    """|r'| = K sqrt(tau_s^2 + tau^4 |b'|^2), theory.md (3.5), per unit s."""
    rng = np.random.default_rng(3)
    w = TrigWire(rng)
    s = regular_points(w)
    h = 1e-5
    def tau_at(ss):
        return cf.frenet(cf.field_jet_from_wire(w.derivs(ss, 3)))[1:]
    bd = cf.field_jet_from_wire(w.derivs(s, 3))
    v, _, tau = cf.frenet(bd)
    tau_s = (tau_at(s + h)[1] - tau_at(s - h)[1]) / (2 * h)
    sp = np.linalg.norm(w.derivs(s, 1)[:, :, 1], axis=-1)
    assert np.allclose(np.sqrt(tau_s ** 2 + tau ** 4 * v ** 2), sp, rtol=1e-6)


def test_bvp_forms_agree():
    rng = np.random.default_rng(4)
    for r in (4, 5, 6):
        z0 = rng.normal(size=(r, 3))
        zf = rng.normal(size=(r, 3))
        T = 1.7
        path = cf.bvp_hermite(z0, zf, T)
        y0 = path.derivs([0.0], r - 1)[0].T
        yf = path.derivs([T], r - 1)[0].T
        assert np.allclose(y0, z0, atol=1e-9)
        assert np.allclose(yf, zf, atol=1e-7)
        assert path.coef.shape[0] == 2 * r
        for t in (0.3, 0.9, 1.5):
            zg = cf.bvp_gramian_state(z0, zf, T, t)
            zh = path.derivs([t], r - 1)[0].T
            assert np.allclose(zg, zh, rtol=1e-7, atol=1e-7)
        # cost = integral of |y^(r)|^2
        x, wq = np.polynomial.legendre.leggauss(30)
        t = 0.5 * T * (x + 1)
        wr = path.derivs(t, r)[:, :, r]
        num = 0.5 * T * np.sum(wq * np.sum(wr ** 2, axis=1))
        assert np.isclose(num, cf.bvp_cost(z0, zf, T), rtol=1e-8)


def test_path_wire_and_checks():
    """A polynomial fitted to a real wire's field jets reproduces that wire."""
    rng = np.random.default_rng(5)
    tested = 0
    while tested < 5:
        w = TrigWire(rng)
        s_reg = regular_points(w, n=300)
        cand = [a for a in np.arange(0.2, 5.5, 0.1)
                if np.sum((s_reg > a) & (s_reg < a + 0.3)) >= 14]
        if not cand:
            continue
        s0 = cand[0]; T = 0.3
        r = 6
        ends = w.derivs([s0, s0 + T], r)
        bd = cf.field_jet_from_wire(ends)             # b^(1..6)
        # flat state needs b itself; set b(s0)=0 and b(s0+T) by quadrature
        bT = cf.accumulate_field(w, [s0, s0 + T], order=30)[-1]
        z0 = np.vstack([np.zeros(3), bd[0].T[: r - 1]])
        zf = np.vstack([bT, bd[1].T[: r - 1]])
        path = cf.bvp_hermite(z0, zf, T)
        t = np.linspace(0, T, 9)
        eps = cf.branch_sign(ends[0, :, 0], bd[0])
        _, rd = cf.path_wire(path, t, eps=eps)
        r_true = w.derivs(s0 + t, 0)[:, :, 0]
        # Hermite interpolant of degree 11 over a short window: close, not exact
        assert np.abs(rd[:, :, 0] - r_true).max() < 1e-3
        assert np.allclose(rd[[0, -1], :, 0], r_true[[0, -1]], atol=1e-8)
        ok, tests = cf.check_path(path, cf.Limits(R_min=1.0, R_max=6.0), eps=eps)
        assert ok, {k: m.all() for k, m in tests.items()}
        bad, _ = cf.check_path(path, cf.Limits(R_min=50.0), eps=eps)
        assert not bad
        L = cf.path_wire_length(path, eps=eps)
        x, wq = np.polynomial.legendre.leggauss(30)
        tt = s0 + 0.5 * T * (x + 1)
        L_true = 0.5 * T * np.sum(wq * np.linalg.norm(w.derivs(tt, 1)[:, :, 1], axis=-1))
        assert abs(L - L_true) < 1e-3 * L_true
        tested += 1


def test_converse_flatness():
    """M1: wires reconstructed from free-standing field curves obey Biot-Savart."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    import m1_converse
    r1, r2, r3 = m1_converse.symbolic()
    assert all(e == 0 for e in r1) and all(e == 0 for e in r2) and r3 == 0
    used, worst = m1_converse.numeric()
    assert used >= 5 and worst < 1e-12


def test_m3_outputs():
    """M3: growth vector, symmetries, and the leaf output against Biot-Savart."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    import m3_outputs as m3
    r1, r2, resid, _ = m3.growth_vector()
    assert (r1, r2) == (3, 6)
    assert all(top == [0, 0, 0] and plus for top, plus, _ in resid)
    scale, rot = m3.symmetries()
    assert scale == [0, 0, 0] and rot == [0, 0, 0]
    rx, ry = m3.leaf_identities()
    assert rx == [0, 0, 0] and ry == [0, 0, 0]
    worst, order = m3.leaf_physical_test(n_cases=8)
    assert worst < 1e-5 and 3.8 < order < 4.2
    assert m3.n_phi_test() < 1e-10


def test_leaf_roundtrip():
    from coilflat import leaf
    rng = np.random.default_rng(0)
    worst = np.zeros(3)
    for _ in range(10):
        w = TrigWire(rng)
        w.c = np.array([0.8, -0.5, 2.8])
        rd = w.derivs(np.linspace(0, 6, 80), 3)
        yd = leaf.output_jet_from_wire(rd)
        m = (np.abs(yd[:, 0, 1]) > 0.02) & (rd[:, 2, 0] > 0.3)
        rec = leaf.wire_jet_from_output(yd[m])
        sc = np.abs(rd[m][..., :3]).max(axis=(0, 1))
        worst = np.maximum(worst, np.abs(rec - rd[m][..., :3]).max(axis=(0, 1)) / sc)
    assert worst.max() < 1e-11


def test_tau_gauge():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    import m4c_tau_gauge as m4c
    worst, ratio = m4c.biot_savart_check(np.random.default_rng(0), n=6)
    assert worst < 1e-4 and 3.8 < ratio < 4.2


def test_m5_length_bound():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    import m5_cost as m5
    lo, med, arc = m5.bound_check(n=300)
    assert lo >= 1.0 and abs(arc - 1.0) < 1e-9
    med_err, _ = m5.length_integrand_check(n=40)
    assert med_err < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

