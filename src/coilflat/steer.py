"""Linear steering in the tau gauge (Phase 4, Q1).

A connection is a C^1 piecewise-cubic P(tau) = (q, p) on given knots.  With
F the vector of knot values and slopes of a component:

    b_x =  K c . Pv            (c: integral minus end terms, theory.md 3.7)
    b_y = -K c . Q
    b_z =  K Q^T A Pv          (theory.md 3.8)

so b_y is linear in q, and with q fixed b_x and b_z are linear in p.  Start
and end states are linear conditions too.  `connect` solves q first (b_y and
its ends), then p (b_x, b_z and its ends), each as an equality-constrained
least-squares problem that minimises a smoothness measure; optional further
rounds alternate q and p, which keeps all three field components exact and
cannot increase the total smoothness measure.

The distance and bend limits are not part of the solve.
"""
import numpy as np

from .axial import axial_matrix
from .planner import TauBranch

_GX, _GW = np.polynomial.legendre.leggauss(5)


def _second_derivative_rows(h, u):
    """Rows of d2/dtau2 of the Hermite basis (value0, value1, slope0, slope1) at u in [0,1]."""
    return np.stack([(-6 + 12 * u) / h ** 2, (6 - 12 * u) / h ** 2, (-4 + 6 * u) / h, (-2 + 6 * u) / h], axis=-1)


def smooth_matrix(taus, power=0.0):
    """H with F^T H F = integral of |tau|^power f''(tau)^2 |dtau|."""
    taus = np.asarray(taus, float)
    n = len(taus)
    H = np.zeros((2 * n, 2 * n))
    for k in range(n - 1):
        h = taus[k + 1] - taus[k]
        u = 0.5 * (_GX + 1.0)
        B = _second_derivative_rows(h, u)
        w = 0.5 * _GW * abs(h) * np.abs(taus[k] + h * u) ** power
        idx = np.array([k, k + 1, n + k, n + k + 1])
        H[np.ix_(idx, idx)] += (B * w[:, None]).T @ B
    return H


def transverse_row(taus):
    """c with c . F = integral of f dtau along the piece minus [tau f] between its ends."""
    taus = np.asarray(taus, float)
    n = len(taus)
    c = np.zeros(2 * n)
    h = np.diff(taus)
    c[:n - 1] += 0.5 * h
    c[1:n] += 0.5 * h
    c[n:2 * n - 1] += h ** 2 / 12.0
    c[n + 1:] -= h ** 2 / 12.0
    c[0] += taus[0]
    c[n - 1] -= taus[-1]
    return c


def solve_constrained(H, C, d):
    """Minimise x^T H x subject to C x = d, by the null-space method: a
    particular solution plus the null space of C, on which the quadratic is
    minimised.  (Solving the KKT system by least squares lost the conditions:
    the entries of H are many orders larger than those of C.)  Returns x and
    the ratio of the smallest to the largest singular value of the
    row-normalised conditions (0 means they are dependent).  A condition
    whose row is zero cannot be influenced: it is left out and the ratio is
    reported as 0, so the caller sees the failure in the residual (R0; such a
    row used to give NaN and "SVD did not converge")."""
    C, d = np.asarray(C, float), np.asarray(d, float)
    scale = np.linalg.norm(C, axis=1, keepdims=True)
    live = scale[:, 0] > 1e-13 * max(scale.max(), 1e-300)
    if not live.all():
        if not live.any():
            return np.zeros(C.shape[1]), 0.0
        x, _ = solve_constrained(H, C[live], d[live])
        return x, 0.0
    Cn, dn = C / scale, d / scale[:, 0]
    U, sv, Vt = np.linalg.svd(Cn, full_matrices=True)
    m = len(sv)
    keep = sv > 1e-10 * sv[0]
    xp = Vt[:m][keep].T @ ((U.T @ dn)[:m][keep] / sv[keep])
    N = Vt[int(keep.sum()):].T
    if N.shape[1]:
        G = N.T @ H @ N
        z = np.linalg.lstsq(G, -N.T @ H @ xp, rcond=1e-13)[0]
        xp = xp + N @ z
    return xp, float(sv[-1] / sv[0])


def _end_rows(n, start, end):
    rows, vals = [], []
    for idx, v in ((0, start[0]), (n, start[1])):
        e = np.zeros(2 * n); e[idx] = 1.0
        rows.append(e); vals.append(v)
    if end is not None:
        for idx, v in ((n - 1, end[0]), (2 * n - 1, end[1])):
            e = np.zeros(2 * n); e[idx] = 1.0
            rows.append(e); vals.append(v)
    return rows, vals


def connect(taus, P0, dP0, field, P1=None, dP1=None, K=1.0, power=0.0, rounds=1):
    """Connection on knots `taus` (in order of travel) from state (P0, dP0)
    with chart-frame field `field` = (b_x, b_y, b_z); the end state (P1, dP1)
    is optional.  rounds = 1 is the two-stage solve; more rounds alternate.
    Returns (TauBranch, info)."""
    taus = np.asarray(taus, float)
    n = len(taus)
    H = smooth_matrix(taus, power)
    c = transverse_row(taus)
    A = axial_matrix(taus)
    end_q = None if P1 is None else (P1[0], dP1[0])
    end_p = None if P1 is None else (P1[1], dP1[1])
    rq, vq = _end_rows(n, (P0[0], dP0[0]), end_q)
    rp, vp = _end_rows(n, (P0[1], dP0[1]), end_p)
    info = dict(rank_q=[], rank_p=[], cost=[])
    # stage 1: q from b_y alone
    Q, s = solve_constrained(H, np.array(rq + [-K * c]), np.array(vq + [field[1]]))
    info["rank_q"].append(s)
    Pv = None
    for r in range(rounds):
        Pv, s = solve_constrained(H, np.array(rp + [K * c, K * (A.T @ Q)]), np.array(vp + [field[0], field[2]]))
        info["rank_p"].append(s)
        info["cost"].append(float(Q @ H @ Q + Pv @ H @ Pv))
        if r + 1 < rounds:
            Q, s = solve_constrained(H, np.array(rq + [-K * c, K * (A @ Pv)]), np.array(vq + [field[1], field[2]]))
            info["rank_q"].append(s)
    br = TauBranch(taus, np.stack([Q[:n], Pv[:n]], axis=1), np.stack([Q[n:], Pv[n:]], axis=1))
    info["residual"] = float(np.linalg.norm(br.field(K) - np.asarray(field, float)))
    info["ok"] = info["residual"] < 1e-8 * max(1.0, float(np.linalg.norm(field)))
    info["reason"] = None if info["ok"] else (
        "no hold on the axial field (q is identically zero, or the conditions are dependent)"
        if min(info["rank_p"] + info["rank_q"]) < 1e-10 else "conditions not met")
    return br, info
