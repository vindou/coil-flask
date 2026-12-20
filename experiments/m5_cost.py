"""M5: cost questions.

(1) Bound  L >= (R_min^2 / K) |delta b|  on random wires and on the extremal
    case (circular arc centred on A).
(2) In the tau gauge: how well does the steering cost rank connections by
    wire length?  Spearman correlation over random targets from one start.
(3) Wire length integrand in the tau gauge, checked against the true length.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat.testwires import TrigWire  # noqa: E402
import m4_leaf_validity as m4  # noqa: E402
import m4c_tau_gauge as tg  # noqa: E402
from m2_validity import perturbed  # noqa: E402
from m2b_free_field import free_field_endpoint  # noqa: E402


def wire_length_and_field(w, s0, s1, panels=40, order=12):
    x, wq = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(s0, s1, panels + 1)
    h = 0.5 * np.diff(edges)
    s = (0.5 * (edges[:-1] + edges[1:]))[:, None] + h[:, None] * x[None, :]
    rd = w.derivs(s.ravel(), 1)
    sp = np.linalg.norm(rd[:, :, 1], axis=1).reshape(panels, order)
    L = float(np.sum((sp @ wq) * h))
    b = cf.accumulate_field(w, edges, order=order)[-1]
    Rmin = np.linalg.norm(rd[:, :, 0], axis=1).min()
    return L, b, Rmin


def bound_check(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n):
        w = TrigWire(rng)
        s0 = rng.uniform(0, 2 * np.pi)
        gap = rng.uniform(0.1, 6.0)
        L, b, Rmin = wire_length_and_field(w, s0, s0 + gap)
        ratios.append(L / (Rmin ** 2 * np.linalg.norm(b)))     # K = 1
    ratios = np.array(ratios)

    class Arc:
        def derivs(self, s, upto):
            s = np.atleast_1d(s)
            out = np.zeros((len(s), 3, upto + 1))
            for j in range(upto + 1):
                out[:, 0, j] = 2.0 * np.cos(s + j * np.pi / 2)
                out[:, 1, j] = 2.0 * np.sin(s + j * np.pi / 2)
            return out

        def __call__(self, s):
            d = self.derivs(s, 1)
            return d[:, :, 0], d[:, :, 1]

    L, b, Rmin = wire_length_and_field(Arc(), 0.0, 5.0)
    return ratios.min(), np.median(ratios), L / (Rmin ** 2 * np.linalg.norm(b))


def path_length(path, tau0, panels=24, order=10):
    x, wq = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0.0, path.T, panels + 1)
    h = 0.5 * np.diff(edges)
    t = ((0.5 * (edges[:-1] + edges[1:]))[:, None] + h[:, None] * x[None, :]).ravel()
    yd = path.derivs(t, 2)
    rd = tg.wire_from_P(tau0 + t, yd[:, :, 1:])
    sp = np.linalg.norm(rd[:, :, 1], axis=1).reshape(panels, order)
    return float(abs(np.sum((sp @ wq) * h)))


def length_integrand_check(seed=1, n=200, r=4, gap=0.1):
    """Same-wire connections: path length against true wire length.
    Returns (median rel error, fraction of connections off by more than 1%)."""
    rng = np.random.default_rng(seed)
    e = []
    for _ in range(n):
        w, s0 = m4.sample_segment(rng, gap)
        inc = tg.true_Y_increment(w, s0, s0 + gap)
        t0, z0 = tg.flat_state(w, s0, r, np.zeros(2))
        t1, zf = tg.flat_state(w, s0 + gap, r, inc)
        L = path_length(tg.connect(z0, zf, t0, t1), t0)
        Lt, _, _ = wire_length_and_field(w, s0, s0 + gap)
        e.append(abs(L - Lt) / Lt)
    e = np.array(e)
    return float(np.median(e)), float((e > 0.01).mean())


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def ranking(n_starts=40, n_targets=40, seed=2, gap=0.3):
    """From one start, many targets (perturbed copies at several sizes).
    Rank by steering cost and by wire length; also by straight-line distance."""
    rng = np.random.default_rng(seed)
    out = {r: [] for r in (2, 3)}
    out_lin = {r: [] for r in (2, 3)}
    regret = {r: [] for r in (2, 3)}
    for _ in range(n_starts):
        w, s0 = m4.sample_segment(rng, gap)
        for r in (2, 3):
            t0, z0 = tg.flat_state(w, s0, r, np.zeros(2))
            cost, length, dist = [], [], []
            r0 = w.derivs([s0], 0)[0, :, 0]
            tries = 0
            while len(cost) < n_targets and tries < 20 * n_targets:
                tries += 1
                w2 = perturbed(w, rng, rng.choice([0.01, 0.03, 0.1, 0.3]))
                s1 = s0 + gap * rng.uniform(0.5, 1.5)
                if not m4.wire_ok(w2, np.array([s1, s1 + 1e-3])):
                    continue
                t1, zf = tg.flat_state(w2, s1, r, np.zeros(2))
                if abs(t1 - t0) < 1e-2 * t0:
                    continue
                zf = free_field_endpoint(z0, zf, t1 - t0)
                path = tg.connect(z0, zf, t0, t1)
                ok, _ = tg.tiers(path, t0)
                if not ok[0]:
                    continue
                cost.append(cf.bvp_cost(z0, zf, abs(t1 - t0)) if t1 > t0 else cf.bvp_cost(zf, z0, abs(t1 - t0)))
                length.append(path_length(path, t0))
                dist.append(np.linalg.norm(w2.derivs([s1], 0)[0, :, 0] - r0))
            if len(cost) < 10:
                continue
            cost, length, dist = map(np.array, (cost, length, dist))
            out[r].append(spearman(cost, length))
            out_lin[r].append(spearman(dist, length))
            # excess length per unit distance when picking the cheapest-by-cost target
            eff = length / dist
            regret[r].append(eff[np.argmin(cost)] / eff.min())
    return ({r: float(np.median(v)) for r, v in out.items()},
            {r: float(np.median(v)) for r, v in out_lin.items()},
            {r: float(np.median(v)) for r, v in regret.items()})


if __name__ == "__main__":
    lo, med, arc = bound_check()
    print(f"bound L K / (R_min^2 |db|): min {lo:.3f}, median {med:.2f} over 2000 random segments; circular arc: {arc:.6f}")
    med, frac = length_integrand_check()
    print(f"tau-gauge path length vs true wire length (order 4, same wire): median rel error {med:.1e}; off by >1% in {frac:.1%}")
    c, d, reg = ranking()
    print("Spearman(steering cost, wire length):", c)
    print("Spearman(straight-line distance, wire length):", d)
    print("length-per-distance of the cheapest-by-cost target relative to the best:", reg)
