"""M2: how often does a polynomial BVP between two valid flat states stay valid?

Endpoints are jets of real wires, so both are valid by construction.

Type A (same wire): z0 at s0 and zf at s0 + gap on one wire, with the true
  accumulated field between them.  Only gaps over which the true wire is itself
  valid are used, so a failure is the polynomial's.  T = gap.
Type B (unrelated): z0 and zf from different wires, field displacement of
  magnitude m * |b'_0| in a random direction; T scanned over a grid and the
  connection counts as valid if any T works.

Validity tiers (sampled at 200 points):
  T1  torsion > 0 and regularity |b' x b''| / (|b'| |b''|) > REG_MIN
  T2  T1 and R_MIN <= |r - A| <= R_MAX
  T3  T2 and wire curvature <= KAPPA_MAX
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat.testwires import TrigWire  # noqa: E402

REG_MIN, R_MIN, R_MAX, KAPPA_MAX = 0.02, 0.5, 8.0, 10.0
NS = 200


def tiers_from_jets(bd, rd):
    """Per-sample masks for the three tiers from b^(1..5) and r^(0..2)."""
    b1, b2 = bd[..., 0], bd[..., 1]
    with np.errstate(all="ignore"):
        v, kappa, tau = cf.frenet(bd)
        reg = np.linalg.norm(np.cross(b1, b2), axis=-1) / (v * np.linalg.norm(b2, axis=-1))
        R = tau
        _, kw = cf.wire_speed_curvature(rd)
        t1 = (tau > 0) & (reg > REG_MIN)
        t2 = t1 & (R >= R_MIN) & (R <= R_MAX)
        t3 = t2 & (kw <= KAPPA_MAX)
    return [np.nan_to_num(m, nan=False).astype(bool) for m in (t1, t2, t3)]


def path_tiers(path, eps):
    t = np.linspace(0, path.T, NS)
    bd, rd = cf.path_wire(path, t, eps=eps, wire_order=2)
    return [m.all() for m in tiers_from_jets(bd, rd)], rd[:, :, 0]


def wire_tiers(w, s):
    rd = w.derivs(s, 5)
    bd = cf.field_jet_from_wire(rd)
    return [m.all() for m in tiers_from_jets(bd, rd[..., :3])]


def flat_state(w, s, r, b):
    bd = cf.field_jet_from_wire(w.derivs([s], r))[0]   # (3, r): b^(1..r)
    return np.vstack([b, bd.T[: r - 1]]), bd


def type_a(rng, gaps, orders, n_pairs):
    out = {}
    for gap in gaps:
        res = {r: np.zeros(3) for r in orders}
        dev = {r: [] for r in orders}
        n = 0
        tries = 0
        while n < n_pairs and tries < 40 * n_pairs:
            tries += 1
            w = TrigWire(rng)
            s0 = rng.uniform(0, 2 * np.pi)
            ss = np.linspace(s0, s0 + gap, NS)
            if not wire_tiers(w, ss)[2]:
                continue
            n += 1
            bT = cf.accumulate_field(w, np.linspace(s0, s0 + gap, 9), order=20)[-1]
            r_true = w.derivs(ss, 0)[:, :, 0]
            for r in orders:
                z0, bd0 = flat_state(w, s0, r, np.zeros(3))
                zf, _ = flat_state(w, s0 + gap, r, bT)
                eps = cf.branch_sign(r_true[0], bd0)
                ok, r_poly = path_tiers(cf.bvp_hermite(z0, zf, gap), eps)
                res[r] += ok
                if ok[0]:
                    dev[r].append(np.abs(r_poly - r_true).max())
        out[gap] = (n, tries, {r: res[r] / max(n, 1) for r in orders},
                    {r: (np.median(dev[r]) if dev[r] else np.nan) for r in orders})
    return out


def regular_state_point(rng):
    while True:
        w = TrigWire(rng)
        s = rng.uniform(0, 2 * np.pi)
        if wire_tiers(w, np.array([s]))[2]:
            rd = w.derivs([s], 3)
            bd = cf.field_jet_from_wire(rd)
            reg = np.linalg.norm(np.cross(bd[0, :, 0], bd[0, :, 1])) / (
                np.linalg.norm(bd[0, :, 0]) * np.linalg.norm(bd[0, :, 1]))
            if reg > 0.1:
                return w, s


def type_b(rng, mags, orders, n_pairs, t_factors=(0.3, 0.5, 1.0, 2.0, 3.0)):
    out = {}
    for m in mags:
        res = {r: np.zeros(3) for r in orders}
        for _ in range(n_pairs):
            w0, s0 = regular_state_point(rng)
            w1, s1 = regular_state_point(rng)
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            for r in orders:
                z0, bd0 = flat_state(w0, s0, r, np.zeros(3))
                speed = np.linalg.norm(bd0[:, 0])
                zf, _ = flat_state(w1, s1, r, m * speed * d)
                eps = cf.branch_sign(w0.derivs([s0], 0)[0, :, 0], bd0)
                best = np.zeros(3, dtype=bool)
                for f in t_factors:
                    ok, _ = path_tiers(cf.bvp_hermite(z0, zf, f * m), eps)
                    best |= np.array(ok)
                res[r] += best
        out[m] = {r: res[r] / n_pairs for r in orders}
    return out


def type_b_aligned(rng, mags, orders, n_pairs, t_factors=(0.5, 0.75, 1.0, 1.5, 2.0)):
    """As type B, but the field displacement is along the average of the two
    endpoint field velocities, the most favourable direction."""
    out = {}
    for m in mags:
        res = {r: np.zeros(3) for r in orders}
        for _ in range(n_pairs):
            w0, s0 = regular_state_point(rng)
            w1, s1 = regular_state_point(rng)
            for r in orders:
                z0, bd0 = flat_state(w0, s0, r, np.zeros(3))
                zf, bd1 = flat_state(w1, s1, r, np.zeros(3))
                zf[0] = m * 0.5 * (bd0[:, 0] + bd1[:, 0])
                eps = cf.branch_sign(w0.derivs([s0], 0)[0, :, 0], bd0)
                best = np.zeros(3, dtype=bool)
                for f in t_factors:
                    ok, _ = path_tiers(cf.bvp_hermite(z0, zf, f * m), eps)
                    best |= np.array(ok)
                res[r] += best
        out[m] = {r: res[r] / n_pairs for r in orders}
    return out


def perturbed(w, rng, delta):
    """A copy of wire w with every coefficient moved by a relative delta."""
    import copy
    w2 = copy.deepcopy(w)
    w2.a = w.a + delta * np.abs(w.a).max() * rng.normal(size=w.a.shape)
    w2.d = w.d + delta * np.abs(w.d).max() * rng.normal(size=w.d.shape)
    w2.c = w.c + delta * np.linalg.norm(w.c) * rng.normal(size=3) / np.sqrt(3)
    return w2


def type_c(rng, gaps, deltas, orders, n_pairs):
    """Start on wire 1, end on a perturbed copy of it (a nearby but different
    design) at parameter s0 + gap.  Measures how far the target jet can be
    from 'the same wire' before the polynomial connection fails."""
    out = {}
    for gap in gaps:
        for delta in deltas:
            res = {r: np.zeros(3) for r in orders}
            miss = []
            n = 0
            while n < n_pairs:
                w = TrigWire(rng)
                s0 = rng.uniform(0, 2 * np.pi)
                if not wire_tiers(w, np.linspace(s0, s0 + gap, NS))[2]:
                    continue
                w2 = perturbed(w, rng, delta)
                if not wire_tiers(w2, np.array([s0 + gap]))[2]:
                    continue
                n += 1
                bT = cf.accumulate_field(w, np.linspace(s0, s0 + gap, 9), order=20)[-1]
                r0 = w.derivs([s0], 0)[0, :, 0]
                miss.append(np.linalg.norm(w2.derivs([s0 + gap], 0)[0, :, 0]
                                           - w.derivs([s0 + gap], 0)[0, :, 0]))
                for r in orders:
                    z0, bd0 = flat_state(w, s0, r, np.zeros(3))
                    zf, _ = flat_state(w2, s0 + gap, r, bT)
                    ok, _ = path_tiers(cf.bvp_hermite(z0, zf, gap), cf.branch_sign(r0, bd0))
                    res[r] += ok
            out[(gap, delta)] = ({r: res[r] / n for r in orders}, float(np.median(miss)))
    return out


def main(n_pairs=300, seed=0):
    rng = np.random.default_rng(seed)
    orders = (4, 5, 6)
    print(f"limits: reg>{REG_MIN}, {R_MIN}<=R<={R_MAX}, wire curvature<={KAPPA_MAX}; {n_pairs} pairs per cell")
    print("\nType A: same wire, true segment valid. Fractions valid at tiers T1/T2/T3; median max deviation from the true wire")
    a = type_a(rng, (0.05, 0.1, 0.2, 0.4, 0.8, 1.6), orders, n_pairs)
    for gap, (n, tries, res, dev) in a.items():
        row = "  ".join(f"r={r}: {res[r][0]:.2f}/{res[r][1]:.2f}/{res[r][2]:.2f} dev {dev[r]:.1e}" for r in orders)
        print(f"gap {gap:4.2f} (n={n}, true wire valid in {n}/{tries}):  {row}")
    print("\nType B: unrelated endpoint jets, random displacement direction, best of 5 durations")
    b = type_b(rng, (0.1, 0.3, 1.0, 3.0), orders, n_pairs)
    for m, res in b.items():
        print(f"|db| = {m:3.1f} |b'|:  " + "  ".join(f"r={r}: {res[r][0]:.3f}/{res[r][1]:.3f}/{res[r][2]:.3f}" for r in orders))
    print("\nType B aligned: displacement along the mean endpoint field velocity")
    c = type_b_aligned(rng, (0.1, 0.3, 1.0, 3.0), orders, n_pairs)
    for m, res in c.items():
        print(f"T scale {m:3.1f}:  " + "  ".join(f"r={r}: {res[r][0]:.3f}/{res[r][1]:.3f}/{res[r][2]:.3f}" for r in orders))
    print("\nType C: end on a perturbed copy of the same wire (T1/T2/T3); 'shift' = median endpoint displacement")
    d = type_c(rng, (0.2, 0.4), (0.003, 0.01, 0.03, 0.1, 0.3), orders, n_pairs)
    for (gap, delta), (res, miss) in d.items():
        print(f"gap {gap:3.1f} delta {delta:5.3f} shift {miss:.3f}:  "
              + "  ".join(f"r={r}: {res[r][0]:.2f}/{res[r][1]:.2f}/{res[r][2]:.2f}" for r in orders))
    return a, b, c, d


if __name__ == "__main__":
    main()
