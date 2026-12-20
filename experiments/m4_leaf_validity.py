"""M4, first piece: the M2 measurement repeated in the leaf output space.

Cases as in m2_validity.py:
  A  both endpoints on the same wire, T = parameter gap
  C  target on a perturbed copy of the wire; field-carrying values y2, y3 at
     the target either fixed (those of the original wire) or free (min cost)

Tiers (200 samples):
  L1  y1 > 0 and |y1'| > Y1P_MIN * (endpoint mean of |y1'|)   [chart regular]
  L2  L1 and R_MIN <= R <= R_MAX
  L3  L2 and wire curvature <= KAPPA_MAX
Same distance and curvature limits as M2.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import leaf  # noqa: E402
from coilflat.testwires import TrigWire  # noqa: E402
from m2_validity import perturbed, R_MIN, R_MAX, KAPPA_MAX, NS  # noqa: E402
from m2b_free_field import free_field_endpoint  # noqa: E402

Y1P_MIN = 0.05


def make_wire(rng):
    """Random wire sitting on the z > 0 side, off the axis."""
    w = TrigWire(rng)
    d = rng.normal(size=3)
    d[2] = abs(d[2]) + 1.0
    w.c = 3.0 * d / np.linalg.norm(d)
    return w


def wire_ok(w, s):
    rd = w.derivs(s, 3)
    yd = leaf.output_jet_from_wire(rd)
    R = np.linalg.norm(rd[:, :, 0], axis=1)
    _, kw = cf.wire_speed_curvature(rd)
    y1p = yd[:, 0, 1]
    mono = np.all(y1p > 0) or np.all(y1p < 0)
    floor = np.abs(y1p).min() > Y1P_MIN * 0.5 * (abs(y1p[0]) + abs(y1p[-1]))
    return bool(np.all(rd[:, 2, 0] > 0.2) and mono and floor
                and np.all((R >= R_MIN) & (R <= R_MAX)) and np.all(kw <= KAPPA_MAX))


def flat_state(w, s, r, field):
    """(r, 3) flat state y^(0..r-1) at s, with y2, y3 values = field."""
    yd = leaf.output_jet_from_wire(w.derivs([s], r - 1))[0]   # (3, r)
    z = yd.T.copy()
    z[0, 1:] = field
    return z


def transverse_increment(w, s0, s1, panels=8, order=20):
    """Integral of (y2', y3') along the wire by Gauss-Legendre."""
    x, wq = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(s0, s1, panels + 1)
    h = 0.5 * np.diff(edges)
    s = (0.5 * (edges[:-1] + edges[1:]))[:, None] + h[:, None] * x[None, :]
    yd = leaf.output_jet_from_wire(w.derivs(s.ravel(), 1))
    f = yd[:, 1:, 1].reshape(panels, order, 2)
    return np.einsum("pqc,q->c", f * h[:, None, None], wq)


def path_tiers(path, ref):
    t = np.linspace(0, path.T, NS)
    yd = path.derivs(t, 3)
    with np.errstate(all="ignore"):
        rd = leaf.wire_jet_from_output(yd)
        R = np.linalg.norm(rd[:, :, 0], axis=1)
        _, kw = cf.wire_speed_curvature(rd)
        y1, y1p = yd[:, 0, 0], yd[:, 0, 1]
        l1 = (y1 > 0) & (np.sign(y1p) == np.sign(y1p[0])) & (np.abs(y1p) > Y1P_MIN * ref)
        l2 = l1 & (R >= R_MIN) & (R <= R_MAX)
        l3 = l2 & (kw <= KAPPA_MAX)
    return [bool(np.nan_to_num(m, nan=False).all()) for m in (l1, l2, l3)], rd[:, :, 0]


def sample_segment(rng, gap):
    while True:
        w = make_wire(rng)
        s0 = rng.uniform(0, 2 * np.pi)
        if wire_ok(w, np.linspace(s0, s0 + gap, NS)):
            return w, s0


def case_a(rng, gaps, orders, n):
    print("Case A: same wire. L1/L2/L3 and median max deviation from the true wire")
    for gap in gaps:
        res = {r: np.zeros(3) for r in orders}
        dev = {r: [] for r in orders}
        for _ in range(n):
            w, s0 = sample_segment(rng, gap)
            inc = transverse_increment(w, s0, s0 + gap)
            r_true = w.derivs(np.linspace(s0, s0 + gap, NS), 0)[:, :, 0]
            for r in orders:
                z0 = flat_state(w, s0, r, np.zeros(2))
                zf = flat_state(w, s0 + gap, r, inc)
                ref = 0.5 * (abs(z0[1, 0]) + abs(zf[1, 0]))
                ok, rp = path_tiers(cf.bvp_hermite(z0, zf, gap), ref)
                res[r] += ok
                if ok[0]:
                    dev[r].append(np.abs(rp - r_true).max())
        print(f"gap {gap:4.2f}:  " + "  ".join(
            f"r={r}: {res[r][0]/n:.2f}/{res[r][1]/n:.2f}/{res[r][2]/n:.2f} dev {np.median(dev[r]) if dev[r] else np.nan:.1e}"
            for r in orders))


def case_c(rng, gaps, deltas, orders, n):
    print("Case C: target on a perturbed copy. L1/L2/L3 with field values fixed | free")
    out = {}
    for gap in gaps:
        for delta in deltas:
            fixed = {r: np.zeros(3) for r in orders}
            free = {r: np.zeros(3) for r in orders}
            shift = []
            k = 0
            while k < n:
                w, s0 = sample_segment(rng, gap)
                w2 = perturbed(w, rng, delta)
                if not wire_ok(w2, np.array([s0 + gap, s0 + gap + 1e-3])):
                    continue
                # the target must lie on the same side of the start in y1
                y1a = leaf.output_jet_from_wire(w.derivs([s0], 1))[0, 0]
                y1b = leaf.output_jet_from_wire(w2.derivs([s0 + gap], 1))[0, 0]
                if np.sign(y1b[0] - y1a[0]) != np.sign(y1a[1]) or np.sign(y1b[1]) != np.sign(y1a[1]):
                    continue
                k += 1
                shift.append(np.linalg.norm(w2.derivs([s0 + gap], 0)[0, :, 0] - w.derivs([s0 + gap], 0)[0, :, 0]))
                inc = transverse_increment(w, s0, s0 + gap)
                for r in orders:
                    z0 = flat_state(w, s0, r, np.zeros(2))
                    zf = flat_state(w2, s0 + gap, r, inc)
                    ref = 0.5 * (abs(z0[1, 0]) + abs(zf[1, 0]))
                    ok, _ = path_tiers(cf.bvp_hermite(z0, zf, gap), ref)
                    fixed[r] += ok
                    zf2 = zf.copy()
                    zf2[:, 1:] = free_field_endpoint(z0[:, 1:], zf[:, 1:], gap)
                    ok, _ = path_tiers(cf.bvp_hermite(z0, zf2, gap), ref)
                    free[r] += ok
            out[(gap, delta)] = (fixed, free)
            print(f"gap {gap:3.1f} delta {delta:5.3f} shift {np.median(shift):.3f}:  " + "  ".join(
                f"r={r}: {fixed[r][0]/n:.2f}/{fixed[r][1]/n:.2f}/{fixed[r][2]/n:.2f} | "
                f"{free[r][0]/n:.2f}/{free[r][1]/n:.2f}/{free[r][2]/n:.2f}" for r in orders))
    return out


def main(n=300, seed=0):
    rng = np.random.default_rng(seed)
    orders = (2, 3, 4)
    case_a(rng, (0.1, 0.2, 0.4, 0.8), orders, n)
    case_c(rng, (0.2, 0.4), (0.003, 0.01, 0.03, 0.1, 0.3), orders, n)


if __name__ == "__main__":
    main()
