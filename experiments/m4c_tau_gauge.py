"""M4c: the leaf output with y1 itself as the path parameter.

Let tau = z^2 / R^3 and P = (q, p) = (x/z, y/z).  Since y2' = K p y1' and
y3' = -K q y1', taking tau as the parameter gives

    wire:   R = 1 / (tau (1 + p^2 + q^2)),  direction (q, p, 1) / sqrt(1+p^2+q^2)
    field:  b_x + K y z / R^3 = K * integral of p dtau  (+ const)
            b_y - K x z / R^3 = -K * integral of q dtau (+ const)

So ANY smooth P(tau) on tau > 0 is a wire on the z > 0 side: there is no chart
condition left to violate.  Flat state of order r: (Y, P, P', ..., P^(r-2))
with Y = integral of P dtau (two components), a chain of integrators in tau.

Repeats cases A and C of M2/M4 in this gauge and checks one batch of
connections against Biot-Savart.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import series as S  # noqa: E402
import m4_leaf_validity as m4  # noqa: E402
from m2_validity import perturbed, R_MIN, R_MAX, KAPPA_MAX, NS  # noqa: E402
from m2b_free_field import free_field_endpoint  # noqa: E402


def sdiff(c):
    """Derivative of a Taylor series (loses one order)."""
    k = np.arange(1, c.shape[-1])
    return c[..., 1:] * k


def tau_jet(w, s, order):
    """tau and d^j P / dtau^j (j = 0..order) at parameter s.  Returns (tau, (2, order+1))."""
    rd = w.derivs([s], order + 1)[0]                     # (3, order+2)
    rho = S.derivs_to_taylor(rd, 0, order + 1)
    x, y, z = rho[0], rho[1], rho[2]
    q2 = S.dot(rho, rho)
    tau = S.mul(S.mul(z, z), S.power(q2, -1.5))
    zinv = S.power(z, -1.0)
    f = [S.mul(x, zinv), S.mul(y, zinv)]                 # q, p as series in s
    dtau_inv = S.power(np.sign(sdiff(tau)[0]) * sdiff(tau), -1.0) * np.sign(sdiff(tau)[0])
    out = np.zeros((2, order + 1))
    for c in range(2):
        g = f[c]
        for j in range(order + 1):
            out[c, j] = g[0]
            if j < order:
                g = S.mul(sdiff(g), dtau_inv[..., : g.shape[-1] - 1])
    return tau[0], out


def wire_from_P(tau, Pd):
    """Wire derivatives with respect to tau from P^(0..m): (N, 3, m+1).

    tau: (N,), Pd: (N, 2, m+1) derivatives of (q, p) with respect to tau.
    """
    m = Pd.shape[-1] - 1
    q = S.derivs_to_taylor(Pd[:, 0, :], 0, m)
    p = S.derivs_to_taylor(Pd[:, 1, :], 0, m)
    ts = np.zeros((len(tau), m + 1))
    ts[:, 0] = tau
    if m >= 1:
        ts[:, 1] = 1.0
    one = np.zeros_like(q)
    one[:, 0] = 1.0
    c2 = S.power(one + S.mul(p, p) + S.mul(q, q), -1.0)
    R = S.mul(c2, S.power(ts, -1.0))
    z = S.mul(R, S.power(c2, 0.5))
    return S.taylor_to_derivs(np.stack([S.mul(q, z), S.mul(p, z), z], axis=1))


def flat_state(w, s, r, Y):
    tau, Pj = tau_jet(w, s, r - 2)
    return tau, np.vstack([Y, Pj.T])                      # (r, 2)


def connect(z0, zf, tau0, tau1):
    return cf.bvp_hermite(z0, zf, tau1 - tau0)


def path_eval(path, tau0, n=NS):
    t = np.linspace(0.0, path.T, n)
    yd = path.derivs(t, 3)                                # Y^(0..3) -> P^(0..2)
    rd = wire_from_P(tau0 + t, yd[:, :, 1:])
    return t, yd, rd


def tiers(path, tau0):
    with np.errstate(all="ignore"):
        _, _, rd = path_eval(path, tau0)
        R = np.linalg.norm(rd[:, :, 0], axis=1)
        _, kw = cf.wire_speed_curvature(rd)
        g2 = (R >= R_MIN) & (R <= R_MAX)
        g3 = g2 & (kw <= KAPPA_MAX)
    return [bool(np.nan_to_num(m, nan=False).all()) for m in (g2, g3)], rd[:, :, 0]


def true_Y_increment(w, s0, s1, panels=8, order=20):
    """Integral of P dtau along the true wire."""
    x, wq = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(s0, s1, panels + 1)
    h = 0.5 * np.diff(edges)
    s = (0.5 * (edges[:-1] + edges[1:]))[:, None] + h[:, None] * x[None, :]
    rd = w.derivs(s.ravel(), 1)
    r, r1 = rd[:, :, 0], rd[:, :, 1]
    R = np.linalg.norm(r, axis=1)
    tau1 = 2 * r[:, 2] * r1[:, 2] / R ** 3 - 3 * r[:, 2] ** 2 * np.sum(r * r1, axis=1) / R ** 5
    P = np.stack([r[:, 0] / r[:, 2], r[:, 1] / r[:, 2]], axis=1)
    f = (P * tau1[:, None]).reshape(panels, order, 2)
    return np.einsum("pqc,q->c", f * h[:, None, None], wq)


def case_a(rng, gaps, orders, n):
    print("Case A: same wire. distance / distance+bend, and median max deviation from the true wire")
    for gap in gaps:
        res = {r: np.zeros(2) for r in orders}
        dev = {r: [] for r in orders}
        for _ in range(n):
            w, s0 = m4.sample_segment(rng, gap)
            inc = true_Y_increment(w, s0, s0 + gap)
            for r in orders:
                t0, z0 = flat_state(w, s0, r, np.zeros(2))
                t1, zf = flat_state(w, s0 + gap, r, inc)
                ok, rp = tiers(connect(z0, zf, t0, t1), t0)
                res[r] += ok
                # deviation: distance from path samples to a dense sampling of the true wire
                rt = w.derivs(np.linspace(s0, s0 + gap, 800), 0)[:, :, 0]
                d = np.linalg.norm(rp[:, None, :] - rt[None, :, :], axis=2).min(axis=1).max()
                dev[r].append(d)
        print(f"gap {gap:4.2f}:  " + "  ".join(
            f"r={r}: {res[r][0]/n:.2f}/{res[r][1]/n:.2f} dev {np.median(dev[r]):.1e}" for r in orders))


def case_c(rng, gaps, deltas, orders, n):
    print("Case C: target on a perturbed copy. distance / distance+bend, field value fixed | free")
    for gap in gaps:
        for delta in deltas:
            fixed = {r: np.zeros(2) for r in orders}
            free = {r: np.zeros(2) for r in orders}
            k = 0
            while k < n:
                w, s0 = m4.sample_segment(rng, gap)
                w2 = perturbed(w, rng, delta)
                if not m4.wire_ok(w2, np.array([s0 + gap, s0 + gap + 1e-3])):
                    continue
                t0, _ = flat_state(w, s0, 2, np.zeros(2))
                t1, _ = flat_state(w2, s0 + gap, 2, np.zeros(2))
                if abs(t1 - t0) < 1e-3 * t0:
                    continue
                k += 1
                inc = true_Y_increment(w, s0, s0 + gap)
                for r in orders:
                    t0, z0 = flat_state(w, s0, r, np.zeros(2))
                    t1, zf = flat_state(w2, s0 + gap, r, inc)
                    fixed[r] += tiers(connect(z0, zf, t0, t1), t0)[0]
                    zf2 = free_field_endpoint(z0, zf, t1 - t0)
                    free[r] += tiers(connect(z0, zf2, t0, t1), t0)[0]
            print(f"gap {gap:3.1f} delta {delta:5.3f}:  " + "  ".join(
                f"r={r}: {fixed[r][0]/n:.2f}/{fixed[r][1]/n:.2f} | {free[r][0]/n:.2f}/{free[r][1]/n:.2f}"
                for r in orders))


def biot_savart_check(rng, n=20, K=1.0):
    """Random valid connections: transverse field from the exact field of a
    fine polyline versus K * [Y] minus the boundary terms."""
    worst, ratios = 0.0, []
    for _ in range(n):
        w, s0 = m4.sample_segment(rng, 0.4)
        w2 = perturbed(w, rng, 0.1)
        t0, z0 = flat_state(w, s0, 3, np.zeros(2))
        t1, zf = flat_state(w2, s0 + 0.4, 3, rng.normal(size=2) * 0.05)
        if abs(t1 - t0) < 1e-2 * t0:
            continue
        path = connect(z0, zf, t0, t1)
        errs = []
        for m in (2000, 4000):
            _, yd, rd = path_eval(path, t0, n=m + 1)
            P3 = rd[:, :, 0]
            b = cf.segment_field(P3[:-1], P3[1:]).sum(axis=0)
            R = np.linalg.norm(P3, axis=1)
            bx = K * (yd[-1, 1, 0] - yd[0, 1, 0]) - K * (P3[-1, 1] * P3[-1, 2] / R[-1] ** 3 - P3[0, 1] * P3[0, 2] / R[0] ** 3)
            by = -K * (yd[-1, 0, 0] - yd[0, 0, 0]) + K * (P3[-1, 0] * P3[-1, 2] / R[-1] ** 3 - P3[0, 0] * P3[0, 2] / R[0] ** 3)
            errs.append(np.hypot(b[0] - bx, b[1] - by))
        worst = max(worst, errs[1] / max(np.hypot(bx, by), 1e-12))
        ratios.append(errs[0] / errs[1])
    return worst, float(np.median(ratios))


def main(n=300, seed=0):
    rng = np.random.default_rng(seed)
    orders = (2, 3, 4)
    worst, ratio = biot_savart_check(rng)
    print(f"Biot-Savart check of tau-gauge connections: worst rel error {worst:.1e}, refinement ratio {ratio:.2f}")
    case_a(rng, (0.1, 0.2, 0.4, 0.8), orders, n)
    case_c(rng, (0.2, 0.4), (0.003, 0.01, 0.03, 0.1, 0.3), orders, n)


if __name__ == "__main__":
    main()
