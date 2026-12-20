"""N7: robustness.

(1) The M4 validity rates (tau gauge, target on a perturbed copy of the wire,
    field value free) on a second, different wire family and with the distance
    floor and bend limit halved and doubled.
(2) The sampling gap: how often does a design accepted at the planner's
    sampling density exceed the bend limit when sampled finely?
(3) A sampling-free certificate for the distance bounds from Bernstein
    coefficients, checked for soundness and tightness on planner designs.

Usage: python3 experiments/n7_robustness.py [part]   (part = 1, 2, 3 or all)
"""
import json
import os
import sys
import time
from math import comb

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.testwires import TrigWire  # noqa: E402
import m4c_tau_gauge as tg  # noqa: E402
from m2b_free_field import free_field_endpoint  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
NS = 200


# ------------------------------------------------------------ wire families

class HelixWire:
    """r(s) = c + (a0 + a1 s)(cos(w s + f) u + sin(w s + f) v) + (p s + q s^2) n:
    a helix of varying radius and pitch about a tilted axis.  Not a
    trigonometric polynomial: radius and height grow polynomially."""

    def __init__(self, rng):
        n = np.array([0.0, 0.0, 1.0]) + 0.35 * rng.normal(size=3)
        self.n = n / np.linalg.norm(n)
        u = np.cross(self.n, [1.0, 0.0, 0.0])
        self.u = u / np.linalg.norm(u)
        self.v = np.cross(self.n, self.u)
        self.c = np.array([0.3, 0.2, 2.2]) + 0.3 * rng.normal(size=3)
        self.a0, self.a1 = rng.uniform(0.5, 1.0), rng.uniform(-0.06, 0.06)
        self.w, self.f = rng.uniform(0.8, 1.6), rng.uniform(0, 2 * np.pi)
        self.p, self.q = rng.uniform(-0.15, 0.15), rng.uniform(-0.01, 0.01)

    def derivs(self, s, upto):
        s = np.atleast_1d(np.asarray(s, dtype=float))
        out = np.zeros((len(s), 3, upto + 1))
        th = self.w * s + self.f

        def E(k):
            return (self.w ** k) * (np.cos(th + k * np.pi / 2)[:, None] * self.u
                                    + np.sin(th + k * np.pi / 2)[:, None] * self.v)

        A = self.a0 + self.a1 * s
        for j in range(upto + 1):
            val = A[:, None] * E(j)
            if j >= 1:
                val = val + j * self.a1 * E(j - 1)
            ax = (self.p * s + self.q * s * s) if j == 0 else (self.p + 2 * self.q * s) if j == 1 else \
                (np.full_like(s, 2 * self.q) if j == 2 else np.zeros_like(s))
            out[:, :, j] = val + ax[:, None] * self.n
        out[:, :, 0] += self.c
        return out

    def perturbed(self, rng, delta):
        import copy
        w2 = copy.deepcopy(self)
        w2.a0 = self.a0 * (1 + delta * rng.normal())
        w2.a1 = self.a1 + delta * 0.06 * rng.normal()
        w2.p = self.p + delta * 0.15 * rng.normal()
        w2.f = self.f + delta * rng.normal()
        w2.c = self.c + delta * np.linalg.norm(self.c) * rng.normal(size=3) / np.sqrt(3)
        return w2


class TrigFamily(TrigWire):
    def __init__(self, rng):
        super().__init__(rng)
        d = rng.normal(size=3)
        d[2] = abs(d[2]) + 1.0
        self.c = 3.0 * d / np.linalg.norm(d)

    def perturbed(self, rng, delta):
        import copy
        w2 = copy.deepcopy(self)
        w2.a = self.a + delta * np.abs(self.a).max() * rng.normal(size=self.a.shape)
        w2.d = self.d + delta * np.abs(self.d).max() * rng.normal(size=self.d.shape)
        w2.c = self.c + delta * np.linalg.norm(self.c) * rng.normal(size=3) / np.sqrt(3)
        return w2


def wire_ok(w, s, thr):
    rd = w.derivs(s, 2)
    r, r1 = rd[:, :, 0], rd[:, :, 1]
    R = np.linalg.norm(r, axis=1)
    tau1 = 2 * r[:, 2] * r1[:, 2] / R ** 3 - 3 * r[:, 2] ** 2 * np.sum(r * r1, axis=1) / R ** 5
    kw = cf.wire_speed_curvature(rd)[1]
    mono = np.all(tau1 > 0) or np.all(tau1 < 0)
    floor = np.abs(tau1).min() > 0.05 * 0.5 * (abs(tau1[0]) + abs(tau1[-1]))
    return bool(np.all(r[:, 2] > 0.2) and mono and floor and R.min() >= thr[0] and R.max() <= 8.0 and kw.max() <= thr[1])


def path_ok(path, tau0, thr):
    with np.errstate(all="ignore"):
        t = np.linspace(0.0, path.T, NS)
        rd = tg.wire_from_P(tau0 + t, path.derivs(t, 3)[:, :, 1:])
        R = np.linalg.norm(rd[:, :, 0], axis=1)
        kw = cf.wire_speed_curvature(rd)[1]
        return bool(np.all(np.isfinite(kw)) and R.min() >= thr[0] and R.max() <= 8.0 and kw.max() <= thr[1])


def part1(n=200, seed=0, gap=0.2):
    rng = np.random.default_rng(seed)
    out = []
    for fam_name, Fam in (("trigonometric", TrigFamily), ("helix", HelixWire)):
        for thr in ((0.5, 10.0), (0.25, 10.0), (1.0, 10.0), (0.5, 5.0), (0.5, 20.0)):
            for delta in (0.01, 0.03, 0.3):
                ok = {2: 0, 3: 0}
                shift = []
                k = tries = 0
                while k < n and tries < 400 * n:
                    tries += 1
                    w = Fam(rng)
                    s0 = rng.uniform(0, 2 * np.pi)
                    if not wire_ok(w, np.linspace(s0, s0 + gap, 60), thr):
                        continue
                    w2 = w.perturbed(rng, delta)
                    if not wire_ok(w2, np.array([s0 + gap, s0 + gap + 1e-3]), thr):
                        continue
                    try:
                        t0, _ = tg.flat_state(w, s0, 2, np.zeros(2))
                        t1, _ = tg.flat_state(w2, s0 + gap, 2, np.zeros(2))
                    except Exception:
                        continue
                    if abs(t1 - t0) < 1e-3 * t0:
                        continue
                    k += 1
                    shift.append(np.linalg.norm(w2.derivs([s0 + gap], 0)[0, :, 0] - w.derivs([s0 + gap], 0)[0, :, 0]))
                    for r in (2, 3):
                        _, z0 = tg.flat_state(w, s0, r, np.zeros(2))
                        _, zf = tg.flat_state(w2, s0 + gap, r, np.zeros(2))
                        zf = free_field_endpoint(z0, zf, t1 - t0)
                        ok[r] += path_ok(tg.connect(z0, zf, t0, t1), t0, thr)
                rec = dict(family=fam_name, R_min=thr[0], kappa_max=thr[1], delta=delta, n=k,
                           shift=float(np.median(shift)) if shift else None,
                           order2=ok[2] / max(k, 1), order3=ok[3] / max(k, 1), acceptance=k / max(tries, 1))
                out.append(rec)
                print(f"{fam_name:14s} R_min {thr[0]:4.2f} kappa {thr[1]:4.1f} delta {delta:5.2f} shift {rec['shift']:.3f} "
                      f"n {k:3d}: order 2 {rec['order2']:.2f}, order 3 {rec['order3']:.2f}", flush=True)
    return out


# ------------------------------------------------------------ sampling gap

def planner_designs():
    out = []
    for name in ("n2_reach.json", "n5_clearance.json"):
        path = os.path.join(RES, name)
        if not os.path.exists(path):
            continue
        for r in json.load(open(path))["records"]:
            if r.get("solved") and r.get("taus"):
                out.append((name, r["idx"], pl.TauBranch(r["taus"], r["P"], r["dP"])))
    return out


def part2():
    designs = planner_designs()
    dens = (12, 24, 40, 200, 1000)
    K = np.array([[br.geometry_summary(d)[2] for d in dens] for _, _, br in designs])
    Rm = np.array([[br.geometry_summary(d)[0] for d in dens] for _, _, br in designs])
    fine = K[:, -1]
    print(f"{len(designs)} planner designs (N2 and N5). Bend limit 10; the planner accepts at 24 samples per interval.")
    for j, d in enumerate(dens[:-1]):
        acc = K[:, j] <= 10.0
        bad = acc & (fine > 10.0)
        print(f"  accepted at {d:4d} samples: {acc.sum()}; of those over the limit at 1000 samples: {bad.sum()} "
              f"(worst {fine[bad].max() if bad.any() else 0:.2f}); largest underestimate of curvature {np.max(fine / K[:, j]):.3f}x")
    print(f"  distance floor: smallest R at 1000 samples {Rm[:, -1].min():.4f}; largest overestimate of R_min at 24 samples "
          f"{np.max(Rm[:, 1] / Rm[:, -1]):.4f}x")
    under = fine / K[:, 1]
    return dict(n=len(designs), over_limit_at_fine=int(((K[:, 1] <= 10) & (fine > 10)).sum()),
                worst_fine=float(fine.max()), margin_needed=float(under.max()),
                quantiles=[float(np.quantile(under, q)) for q in (0.5, 0.9, 0.99, 1.0)])


# -------------------------------------------------- distance certificate

def bern_mul(a, b):
    """Bernstein coefficients of the product of two Bernstein polynomials."""
    m, n = len(a) - 1, len(b) - 1
    out = np.zeros(m + n + 1)
    for i in range(m + 1):
        for j in range(n + 1):
            out[i + j] += comb(m, i) * comb(n, j) / comb(m + n, i + j) * a[i] * b[j]
    return out


def bern_raise(a, n):
    """Degree elevation to degree n."""
    a = np.asarray(a, float)
    while len(a) - 1 < n:
        m = len(a) - 1
        b = np.zeros(m + 2)
        for i in range(m + 2):
            b[i] = (i / (m + 1)) * (a[i - 1] if i > 0 else 0.0) + (1 - i / (m + 1)) * (a[i] if i <= m else 0.0)
        a = b
    return a


def distance_certificate(br, splits=0):
    """Guaranteed bounds R_lo <= R(tau) <= R_hi over the whole branch.

    On each knot interval P is a cubic, so g(u) = tau(u) (1 + |P(u)|^2) is a
    degree-7 polynomial and R = 1 / g.  Its Bernstein coefficients bound g, so
    1/max and 1/min of them bound R.  `splits` halves every interval that many
    times first (tighter, more work)."""
    taus, P, dP = br.taus, br.P, br.dP
    for _ in range(splits):
        mid = 0.5 * (taus[:-1] + taus[1:])
        d = br.derivs(mid)
        t2 = np.empty(2 * len(taus) - 1); P2 = np.empty((len(t2), 2)); d2 = np.empty((len(t2), 2))
        t2[0::2], t2[1::2] = taus, mid
        P2[0::2], P2[1::2] = P, d[:, :, 0]
        d2[0::2], d2[1::2] = dP, d[:, :, 1]
        taus, P, dP = t2, P2, d2
        br = pl.TauBranch(taus, P, dP)
    lo, hi = np.inf, -np.inf
    for i in range(len(taus) - 1):
        h = taus[i + 1] - taus[i]
        g = np.ones(7)
        for c in range(2):
            b = np.array([P[i, c], P[i, c] + dP[i, c] * h / 3, P[i + 1, c] - dP[i + 1, c] * h / 3, P[i + 1, c]])
            g = g + bern_mul(b, b)
        g = bern_mul(np.array([taus[i], taus[i + 1]]), g)
        if g.min() <= 0:
            return 0.0, np.inf
        lo, hi = min(lo, 1.0 / g.max()), max(hi, 1.0 / g.min())
    return lo, hi


def part3():
    designs = planner_designs()
    rows = []
    t_cert = {0: 0.0, 1: 0.0, 2: 0.0}
    t_samp = 0.0
    for _, _, br in designs:
        t0 = time.perf_counter()
        x = br.wire(br.sample_taus(12), order=0)[:, :, 0]
        t_samp += time.perf_counter() - t0
        true = np.linalg.norm(br.wire(br.sample_taus(2000), order=0)[:, :, 0], axis=1)
        rec = dict(true_min=true.min(), true_max=true.max(), sampled_min=np.linalg.norm(x, axis=1).min())
        for s in (0, 1, 2):
            t0 = time.perf_counter()
            lo, hi = distance_certificate(br, s)
            t_cert[s] += time.perf_counter() - t0
            rec[f"lo{s}"], rec[f"hi{s}"] = lo, hi
        rows.append(rec)
    tm = np.array([r["true_min"] for r in rows]); tM = np.array([r["true_max"] for r in rows])
    print(f"{len(rows)} planner designs; distance floor 0.5")
    for s in (0, 1, 2):
        lo = np.array([r[f"lo{s}"] for r in rows]); hi = np.array([r[f"hi{s}"] for r in rows])
        print(f"  {s} halvings: sound on all: {bool(np.all(lo <= tm + 1e-12) and np.all(hi >= tM - 1e-12))}; "
              f"lower bound / true minimum: median {np.median(lo / tm):.3f}, worst {np.min(lo / tm):.3f}; "
              f"certifies R >= 0.5 on {int((lo >= 0.5).sum())} of {len(rows)}; time {t_cert[s] * 1e3 / len(rows):.2f} ms per design")
    print(f"  sampling at 12 points per interval: {t_samp * 1e3 / len(rows):.2f} ms per design; "
          f"its minimum over the true minimum: worst {np.max(np.array([r['sampled_min'] for r in rows]) / tm):.4f}")
    return rows


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = {}
    if part in ("2", "all"):
        out["sampling_gap"] = part2()
    if part in ("3", "all"):
        part3()
    if part in ("1", "all"):
        out["validity"] = part1()
    if out:
        json.dump(out, open(os.path.join(RES, f"n7_robustness_{part}.json"), "w"))
