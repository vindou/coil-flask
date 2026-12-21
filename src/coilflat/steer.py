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


def smooth_matrix(taus, power=0.0, weight=None):
    """H with F^T H F = integral of |tau|^power f''(tau)^2 |dtau|; `weight`, a
    function of an array of tau, replaces |tau|^power when given."""
    taus = np.asarray(taus, float)
    n = len(taus)
    H = np.zeros((2 * n, 2 * n))
    for k in range(n - 1):
        h = taus[k + 1] - taus[k]
        u = 0.5 * (_GX + 1.0)
        B = _second_derivative_rows(h, u)
        tk = taus[k] + h * u
        w = 0.5 * _GW * abs(h) * (np.abs(tk) ** power if weight is None else weight(tk))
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
            if v is None:                     # R4: an end condition on the slope alone (or the value alone)
                continue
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


# ---------------------------------------------------------------- joint steering (Phase 5, R1)

def min_norm_on_quadric(S, l, delta, tol=1e-13):
    """Global minimiser of |w|^2 subject to w^T S w + l . w = delta (S symmetric).

    Stationary points are w(mu) = (mu/2) (I - mu S)^-1 l with phi(mu) = delta,
    phi(mu) = sum_i g_i^2 (mu/2)(1 - mu s_i/2) / (1 - mu s_i)^2 in the
    eigenbasis of S (g = E^T l).  The global minimiser is the one with
    I - mu S positive semidefinite, i.e. mu between 1/s_min and 1/s_max, where
    phi increases strictly (phi' = sum g_i^2 / (2 (1 - mu s_i)^3)), so the root
    is unique.  Degenerate case: l has no component on the extreme
    eigenvectors and delta lies beyond phi's finite limit at that end; then
    mu sits at the end and the remainder is made up along an extreme
    eigenvector (two minimisers of equal norm; the + sign is returned).

    Returns (w, info) with info = dict(mu, case, n_extreme) or (None, info)
    when the quadric is empty."""
    S = 0.5 * (np.asarray(S, float) + np.asarray(S, float).T)
    l = np.asarray(l, float)
    s, E = np.linalg.eigh(S)
    g = E.T @ l
    if abs(delta) <= tol * max(1.0, float(g @ g)) :
        return np.zeros(len(l)), dict(mu=0.0, case="trivial")
    scale = max(abs(s[0]), abs(s[-1]))
    up = delta > 0
    s_ext = s[-1] if up else s[0]
    if scale == 0.0 or (s_ext > 0) != up or abs(s_ext) <= 1e-14 * scale:
        # no curvature of the right sign: the constraint is linear (or one-sided) in that direction
        if scale <= 1e-300:
            if g @ g == 0:
                return None, dict(case="empty")
            return l * delta / (l @ l), dict(mu=np.inf, case="linear")
        end = np.inf if up else -np.inf
    else:
        end = 1.0 / s_ext

    def w_of(mu, mask=None):
        with np.errstate(all="ignore"):
            w = 0.5 * mu * g / (1.0 - mu * s)
        if mask is not None:
            w[mask] = 0.0
        return w

    def phi(mu, mask=None):
        w = w_of(mu, mask)
        return float(np.sum(s * w * w + g * w))

    if np.isfinite(end):
        ext = np.abs(s - s_ext) <= 1e-9 * scale
        mu_hi = None
        for k in range(1, 15):
            mu = end * (1.0 - 10.0 ** (-k))
            if (phi(mu) - delta) * (1 if up else -1) >= 0:
                mu_hi = mu
                break
        if mu_hi is None:
            # degenerate case: finish along an extreme eigenvector
            rest = delta - phi(end, ext)
            if rest * s_ext < 0:
                return None, dict(case="empty")
            w = w_of(end, ext)
            i = int(np.flatnonzero(ext)[-1 if up else 0])
            w[i] = np.sqrt(rest / s_ext)
            return E @ w, dict(mu=end, case="degenerate", n_extreme=int(ext.sum()))
    else:
        mu_hi = 1.0 if up else -1.0
        for _ in range(200):
            if (phi(mu_hi) - delta) * (1 if up else -1) >= 0:
                break
            mu_hi *= 2.0
        else:
            return None, dict(case="empty")
    a, b = 0.0, mu_hi
    fa, fb = -delta, phi(b) - delta
    from scipy.optimize import brentq
    mu = brentq(lambda m: phi(m) - delta, a, b, xtol=1e-15 * abs(b), rtol=1e-15, maxiter=200) if fa * fb < 0 else b
    return E @ w_of(mu), dict(mu=float(mu), case="regular")


def _reduce(H, C, d):
    """Minimum-H solution x0 of C x = d and a basis U of the null space of C
    with U^T H U = I (so every solution is x0 + U a with cost x0^T H x0 + |a|^2)."""
    x0, ratio = solve_constrained(H, C, d)
    scale = np.linalg.norm(C, axis=1, keepdims=True)
    _, sv, Vt = np.linalg.svd(C / scale, full_matrices=True)
    N = Vt[int((sv > 1e-10 * sv[0]).sum()):].T
    G = N.T @ H @ N
    G = 0.5 * (G + G.T)
    ev, W = np.linalg.eigh(G)
    good = ev > 1e-12 * ev[-1]
    U = N @ (W[:, good] / np.sqrt(ev[good]))
    return x0, U, ratio, int((~good).sum())


def connect_joint(taus, P0, dP0, field, P1=None, dP1=None, K=1.0, power=0.0, H=None):
    """Joint steering: the smoothest (q, p) together that meets the start
    state, the optional end state and the field.  The transverse field and the
    end conditions are linear and are removed; the axial field is the one
    quadratic equation left, solved by `min_norm_on_quadric`.  `H` overrides
    the smoothness matrix (a pair (Hq, Hp) or one matrix for both).
    Returns (TauBranch or None, info)."""
    taus = np.asarray(taus, float)
    n = len(taus)
    if H is None:
        Hq = Hp = smooth_matrix(taus, power)
    elif isinstance(H, tuple):
        Hq, Hp = H
    else:
        Hq = Hp = H
    c = transverse_row(taus)
    A = axial_matrix(taus)
    if P1 is None and dP1 is None:
        end_q = end_p = None
    else:                                     # either part of the end state may be left free (R4: slope alone)
        end_q = (None if P1 is None else P1[0], None if dP1 is None else dP1[0])
        end_p = (None if P1 is None else P1[1], None if dP1 is None else dP1[1])
    rq, vq = _end_rows(n, (P0[0], dP0[0]), end_q)
    rp, vp = _end_rows(n, (P0[1], dP0[1]), end_p)
    Q0, U, sq, dq = _reduce(Hq, np.array(rq + [-K * c]), np.array(vq + [field[1]]))
    Pv0, V, sp, dp = _reduce(Hp, np.array(rp + [K * c]), np.array(vp + [field[0]]))
    M = U.T @ A @ V
    na, nb = U.shape[1], V.shape[1]
    S = np.zeros((na + nb, na + nb))
    S[:na, na:] = 0.5 * M
    S[na:, :na] = 0.5 * M.T
    l = np.concatenate([U.T @ (A @ Pv0), V.T @ (A.T @ Q0)])
    delta = field[2] / K - Q0 @ A @ Pv0
    w, sol = min_norm_on_quadric(S, l, delta)
    info = dict(rank_q=sq, rank_p=sp, dropped=dq + dp, delta=float(delta), **sol)
    if w is None:
        info.update(ok=False, reason="the axial condition has no solution", residual=np.inf)
        return None, info
    Q, Pv = Q0 + U @ w[:na], Pv0 + V @ w[na:]
    br = TauBranch(taus, np.stack([Q[:n], Pv[:n]], axis=1), np.stack([Q[n:], Pv[n:]], axis=1))
    info["cost"] = float(Q @ Hq @ Q + Pv @ Hp @ Pv)
    info["residual"] = float(np.linalg.norm(br.field(K) - np.asarray(field, float)))
    info["ok"] = info["residual"] < 1e-8 * max(1.0, float(np.linalg.norm(field)))
    info["reason"] = None if info["ok"] else "conditions not met"
    return br, info


def geometric_weight(br, peak=0.0, kappa_ref=10.0, floor=1e-3):
    """Weight w(tau) for which the integral of w |P''|^2 dtau approximates the
    integral of curvature^2 along the wire `br`: w = R^2 / |dX/dtau|^3, the
    leading term when P'' dominates the wire's second derivative.  With
    peak > 0 the weight is raised where br bends hard, by (1 + (kappa /
    kappa_ref)^2)^peak.  Returns a function of tau (linear interpolation)."""
    from .core import wire_speed_curvature
    ts = br.sample_taus(8)
    with np.errstate(all="ignore"):
        rd = br.wire(ts, order=2)
        R = np.linalg.norm(rd[:, :, 0], axis=1)
        sp, kap = wire_speed_curvature(rd)
        w = R ** 2 / sp ** 3
        if peak:
            w = w * (1.0 + (kap / kappa_ref) ** 2) ** peak
    w = np.where(np.isfinite(w), w, np.nanmax(w[np.isfinite(w)]) if np.isfinite(w).any() else 1.0)
    w = np.maximum(w, floor * w.max())
    order = np.argsort(ts)
    ts, w = ts[order], w[order]
    return lambda t: np.interp(t, ts, w)


def connect_reweighted(taus, P0, dP0, field, P1=None, dP1=None, K=1.0, rounds=3, peak=0.0, kappa_ref=10.0):
    """Joint steering with the smoothness weight recomputed from the previous
    solution (`geometric_weight`); every round is one joint solve, so the field
    and the end conditions are exact after each.  Returns the list of
    (TauBranch, info) of all rounds, the unweighted solve first."""
    out = [connect_joint(taus, P0, dP0, field, P1=P1, dP1=dP1, K=K)]
    for _ in range(rounds):
        br = out[-1][0]
        if br is None or not np.all(np.isfinite(br.P)):
            break
        H = smooth_matrix(taus, weight=geometric_weight(br, peak=peak, kappa_ref=kappa_ref))
        out.append(connect_joint(taus, P0, dP0, field, P1=P1, dP1=dP1, K=K, H=H))
    return out


# ---------------------------------------------------------------- the working primitive (Phase 5, R2/R3)

def _within(br, lim, per_interval, rho_max=None):
    if br is None or not (np.all(np.isfinite(br.P)) and np.all(np.isfinite(br.dP))):
        return False
    if rho_max is not None and np.abs(br.P).max() > rho_max:
        return False
    with np.errstate(all="ignore"):
        return bool(br.limits_ok(lim, per_interval=per_interval))


def connect_best(taus, P0, dP0, field, lim, P1=None, dP1=None, K=1.0, rounds=4, peak=1.0, per_interval=200, rho_max=None):
    """Joint steering, then up to `rounds` reweighted rounds; the first
    solution within `lim` (sampled at `per_interval` per knot interval) is
    returned, else None.  Returns (TauBranch or None, number of solves)."""
    br, info = connect_joint(taus, P0, dP0, field, P1=P1, dP1=dP1, K=K)
    n = 1
    for r in range(rounds + 1):
        if br is None or not info["ok"] or not np.all(np.isfinite(br.P)):
            return None, n
        if _within(br, lim, per_interval, rho_max):
            return br, n
        if r == rounds:
            break
        H = smooth_matrix(taus, weight=geometric_weight(br, peak=peak, kappa_ref=lim.kappa_max))
        br, info = connect_joint(taus, P0, dP0, field, P1=P1, dP1=dP1, K=K, H=H)
        n += 1
    return None, n


def candidate_charts(x0, x1, rng, n=12, spread=0.6, first=None):
    """Chart axes for a connection between world points x0 and x1: the mean
    direction of the two, then axes scattered about it; `first` (a Chart) is tried before them."""
    from .charts import Chart
    mid = x0 / np.linalg.norm(x0) + x1 / np.linalg.norm(x1)
    if np.linalg.norm(mid) < 1e-6:
        mid = np.cross(x0, rng.normal(size=3))
    mid = mid / np.linalg.norm(mid)
    out = [first] if first is not None else []
    out.append(Chart(mid))
    # axes beyond either end: for an arc about A, tau rises and falls in a chart centred between the ends,
    # and is monotone only in a chart whose axis lies off to one side (PROGRESS.md P6, R3)
    e0, e1 = x0 / np.linalg.norm(x0), x1 / np.linalg.norm(x1)
    side = [Chart(e0 + c * (e1 - e0)) for c in (1.6, -0.6, 2.4, -1.4) if np.linalg.norm(e0 + c * (e1 - e0)) > 1e-6]
    rand = [Chart(mid + spread * rng.normal(size=3)) for _ in range(n)]
    mixed = [c for pair in zip(side, rand) for c in pair] + rand[len(side):]
    out += mixed[:max(0, n - 1)]
    return out


def connect_world(x0, t0, x1, t1, field, lim, rng, K=1.0, knots=12, rounds=4, peak=1.0, n_charts=12, first=None,
                  min_rate=0.02, min_span=1.05, rho_max=3.0, per_interval=200, accept=None):
    """A wire from world state (x0, t0) to world state (x1, t1) (points and unit
    tangents in the direction of travel) whose field at A is `field` (world
    frame), within `lim`.  Tries `connect_best` in several charts.  Returns
    (chart, TauBranch, info) or (None, None, info)."""
    info = dict(charts_usable=0, solves=0)
    for ch in candidate_charts(np.asarray(x0, float), np.asarray(x1, float), rng, n_charts, first=first):
        try:
            r0, r1 = ch.root(x0, t0), ch.root(x1, t1)
        except ValueError:
            continue
        if r0[3] != r1[3] or (r1[0] - r0[0]) * r0[3] <= 0 or min(r0[4], r1[4]) < min_rate:
            continue
        if max(r0[0], r1[0]) / min(r0[0], r1[0]) < min_span:
            continue
        info["charts_usable"] += 1
        br, n = connect_best(np.linspace(r0[0], r1[0], knots), r0[1], r0[2], ch.field_to_chart(field), lim, P1=np.asarray(r1[1]),
                             dP1=np.asarray(r1[2]), K=K, rounds=rounds, peak=peak, per_interval=per_interval, rho_max=rho_max)
        info["solves"] += n
        if br is not None and (accept is None or accept(ch, br)):
            return ch, br, info
    return None, None, info
