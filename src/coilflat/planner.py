"""Tree planner in the tau gauge (theory.md Section 4).

A branch is a C^1 piecewise-cubic P(tau) through knots with explicit slopes.
Between two knots the cubic is the order-3 connection with the transverse
value Y left free (it minimises the integral of |P''|^2 for given P, P' at
both ends).

Axis z, A at the origin, side z > 0, K = 1 unless given.
"""
import time
from dataclasses import dataclass

import numpy as np

from . import series as S
from .core import wire_speed_curvature


def wire_from_P(tau, Pd):
    """Wire derivatives with respect to tau from P and its derivatives.

    tau: (N,), Pd: (N, 2, m+1) derivatives of (q, p).  Returns (N, 3, m+1).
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


def position(tau, P):
    """Wire points for arrays tau (N,), P (N, 2)."""
    g = 1.0 + np.sum(P * P, axis=1)
    zc = 1.0 / (tau * g ** 1.5)
    return np.stack([P[:, 0] * zc, P[:, 1] * zc, zc], axis=1)


def boundary_terms(r):
    """(y z / R^3, x z / R^3) for points r (..., 3)."""
    R3 = np.linalg.norm(r, axis=-1) ** 3
    return np.stack([r[..., 1] * r[..., 2] / R3, r[..., 0] * r[..., 2] / R3], axis=-1)


@dataclass
class Limits:
    R_min: float = 0.5
    R_max: float = 8.0
    kappa_max: float = 10.0


_GX, _GW = np.polynomial.legendre.leggauss(8)

# Samples per knot interval for the check of a finished branch.  At 24, one accepted
# design in ten exceeded the bend limit when sampled finely (PROGRESS.md N7); at 200, none did.
FINAL_SAMPLES = 200


class TauBranch:
    """C^1 piecewise-cubic Hermite P(tau) with explicit knot slopes.

    Knots are in order of travel along the wire; tau may increase or decrease
    along it, but must be monotone.  Fields are for that direction of travel."""

    def __init__(self, taus, P, dP):
        self.taus = np.asarray(taus, dtype=float)
        self.P = np.asarray(P, dtype=float)
        self.dP = np.asarray(dP, dtype=float)

    def Y_increment(self):
        h = np.diff(self.taus)[:, None]
        return np.sum(0.5 * h * (self.P[:-1] + self.P[1:])
                      + h ** 2 / 12.0 * (self.dP[:-1] - self.dP[1:]), axis=0)

    def derivs(self, tau):
        """P and its first three derivatives at tau: (N, 2, 4)."""
        tau = np.atleast_1d(tau)
        sg = 1.0 if self.taus[-1] >= self.taus[0] else -1.0
        i = np.clip(np.searchsorted(sg * self.taus, sg * tau, side="right") - 1, 0, len(self.taus) - 2)
        h = (self.taus[i + 1] - self.taus[i])[:, None]
        u = ((tau - self.taus[i])[:, None]) / h
        p0, p1, m0, m1 = self.P[i], self.P[i + 1], self.dP[i] * h, self.dP[i + 1] * h
        a = 2 * p0 - 2 * p1 + m0 + m1
        b = -3 * p0 + 3 * p1 - 2 * m0 - m1
        out = np.zeros((len(tau), 2, 4))
        out[:, :, 0] = ((a * u + b) * u + m0) * u + p0
        out[:, :, 1] = ((3 * a * u + 2 * b) * u + m0) / h
        out[:, :, 2] = (6 * a * u + 2 * b) / h ** 2
        out[:, :, 3] = 6 * a / h ** 3
        return out

    def wire(self, tau, order=2):
        tau = np.atleast_1d(tau)
        return wire_from_P(tau, self.derivs(tau)[:, :, : order + 1])

    def sample_taus(self, per_interval):
        parts = [np.linspace(a, b, per_interval, endpoint=False)
                 for a, b in zip(self.taus[:-1], self.taus[1:])]
        return np.concatenate(parts + [self.taus[-1:]])

    def _gauss(self):
        a, b = self.taus[:-1], self.taus[1:]
        h = 0.5 * (b - a)
        t = ((0.5 * (a + b))[:, None] + h[:, None] * _GX[None, :]).ravel()
        return t, h

    def axial_and_length(self, K=1.0):
        """Axial field integral of K (x y' - y x') / R^3, and wire length."""
        t, h = self._gauss()
        rd = self.wire(t, order=1)
        r, r1 = rd[:, :, 0], rd[:, :, 1]
        f = K * (r[:, 0] * r1[:, 1] - r[:, 1] * r1[:, 0]) / np.linalg.norm(r, axis=1) ** 3
        sp = np.linalg.norm(r1, axis=1)
        n = len(h)
        return (float(np.sum((f.reshape(n, -1) @ _GW) * h)),
                float(np.sum((sp.reshape(n, -1) @ _GW) * np.abs(h))))

    def transverse_field(self, K=1.0):
        """(b_x, b_y) from the closed form, theory.md (3.7)."""
        dYq, dYp = self.Y_increment()
        ends = position(self.taus[[0, -1]], self.P[[0, -1]])
        d = boundary_terms(ends[1]) - boundary_terms(ends[0])
        return np.array([K * dYp - K * d[0], -K * dYq + K * d[1]])

    def field(self, K=1.0):
        return np.append(self.transverse_field(K), self.axial_and_length(K)[0])

    def limits_ok(self, lim, per_interval=12):
        with np.errstate(all="ignore"):
            rd = self.wire(self.sample_taus(per_interval), order=2)
            R = np.linalg.norm(rd[:, :, 0], axis=1)
            kw = wire_speed_curvature(rd)[1]
            return bool(np.all(np.isfinite(kw)) and R.min() >= lim.R_min
                        and R.max() <= lim.R_max and kw.max() <= lim.kappa_max)

    def geometry_summary(self, per_interval=12):
        rd = self.wire(self.sample_taus(per_interval), order=2)
        R = np.linalg.norm(rd[:, :, 0], axis=1)
        return R.min(), R.max(), wire_speed_curvature(rd)[1].max()


# ------------------------------------------------------------ finalisation

def _bump(taus):
    u = (taus - taus[0]) / (taus[-1] - taus[0])
    g = np.sin(np.pi * u) ** 2
    dg = np.pi * np.sin(2 * np.pi * u) / (taus[-1] - taus[0])
    return g, dg


def correct_transverse(br, target_xy, K=1.0):
    """Shift P by c * g(tau), g a smooth bump vanishing with zero slope at both
    ends, with c chosen in closed form so the transverse field is exact."""
    g, dg = _bump(br.taus)
    unit = TauBranch(br.taus, br.P + g[:, None] * np.array([1.0, 0.0]),
                     br.dP + dg[:, None] * np.array([1.0, 0.0]))
    gain = unit.Y_increment()[0] - br.Y_increment()[0]
    need = target_xy - br.transverse_field(K)
    c = np.array([-need[1] / K, need[0] / K]) / gain      # (q, p) components
    return TauBranch(br.taus, br.P + g[:, None] * c[None, :], br.dP + dg[:, None] * c[None, :])


def twist(br, gamma):
    """Rotate P(tau) about the axis by gamma * g(tau); ends and end slopes fixed."""
    g, dg = _bump(br.taus)
    a = gamma * g
    c, s = np.cos(a), np.sin(a)
    P = np.stack([c * br.P[:, 0] - s * br.P[:, 1], s * br.P[:, 0] + c * br.P[:, 1]], axis=1)
    JP = np.stack([-P[:, 1], P[:, 0]], axis=1)
    dPr = np.stack([c * br.dP[:, 0] - s * br.dP[:, 1], s * br.dP[:, 0] + c * br.dP[:, 1]], axis=1)
    return TauBranch(br.taus, P, dPr + (gamma * dg)[:, None] * JP)


def finalise(br, target, lim, K=1.0, gammas=np.linspace(-1.2, 1.2, 13), tol=1e-10):
    """Make the transverse field exact (closed form) and the axial field exact
    (bisection on one twist parameter).  Returns a branch meeting the limits
    or None."""
    def build(gm):
        return correct_transverse(twist(br, gm), target[:2], K)

    def resid(gm):
        return build(gm).axial_and_length(K)[0] - target[2]

    vals = np.array([resid(g) for g in gammas])
    order = np.argsort(np.abs(gammas[:-1] + gammas[1:]))      # try small twists first
    for i in order:
        if not np.sign(vals[i]) * np.sign(vals[i + 1]) < 0:
            continue
        lo, hi, flo = gammas[i], gammas[i + 1], vals[i]
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            fm = resid(mid)
            if np.sign(fm) == np.sign(flo):
                lo, flo = mid, fm
            else:
                hi = mid
        out = build(0.5 * (lo + hi))
        if abs(out.axial_and_length(K)[0] - target[2]) < tol and out.limits_ok(lim, per_interval=FINAL_SAMPLES):
            return out
    return None


def _modes(taus, n_modes):
    """Smooth correction profiles vanishing with zero slope at both ends:
    g_k(u) = sin^2(pi u) cos(k pi u), with their tau-derivatives."""
    span = taus[-1] - taus[0]
    u = (taus - taus[0]) / span
    s2 = np.sin(np.pi * u) ** 2
    ds2 = np.pi * np.sin(2 * np.pi * u)
    g, dg = [], []
    for k in range(n_modes):
        c, dc = np.cos(k * np.pi * u), -k * np.pi * np.sin(k * np.pi * u)
        g.append(s2 * c)
        dg.append((ds2 * c + s2 * dc) / span)
    return np.array(g), np.array(dg)


def apply_modes(br, coef):
    """P + sum_k coef[k] g_k, coef of shape (n_modes, 2)."""
    g, dg = _modes(br.taus, coef.shape[0])
    return TauBranch(br.taus, br.P + g.T @ coef, br.dP + dg.T @ coef)


def finalise_modes(br, target, lim, K=1.0, n_modes=4, iters=12, tol=1e-10, max_coef=1.0):
    """Minimum-norm correction over smooth modes that makes all three field
    components exact.  The transverse part is linear in the coefficients; the
    axial part is not, so a few Gauss-Newton steps are taken with a numerical
    Jacobian.  Returns a branch meeting the limits, or None."""
    coef = np.zeros((n_modes, 2))
    h = 1e-6
    for _ in range(iters):
        cur = apply_modes(br, coef)
        f = cur.field(K)
        if not np.all(np.isfinite(f)):
            return None
        res = target - f
        if np.linalg.norm(res) < tol:
            return cur if cur.limits_ok(lim, per_interval=FINAL_SAMPLES) else None
        J = np.zeros((3, 2 * n_modes))
        for j in range(2 * n_modes):
            d = np.zeros(2 * n_modes)
            d[j] = h
            J[:, j] = (apply_modes(br, coef + d.reshape(n_modes, 2)).field(K) - f) / h
        step = np.linalg.pinv(J) @ res
        coef = coef + step.reshape(n_modes, 2)
        if np.abs(coef).max() > max_coef:
            return None
    return None


# -------------------------------------------------------------------- tree

@dataclass
class PlanParams:
    tau_max: float = 1.6
    tau_min: float = 0.06
    rho_max: float = 1.5
    dtau: tuple = (0.03, 0.15)
    acc: tuple = (1.0, 60.0)        # range of |P''| sampled (log-uniform)
    n_controls: int = 6
    greedy: float = 0.3          # probability of a step aimed at the target field
    field_rrt: float = 0.4       # probability of a step aimed at a random field
    top_k: int = 8
    attempt_radius: float = 0.15
    max_nodes: int = 4000
    max_attempts: int = 300
    time_limit: float = 60.0
    keep_tree: bool = False
    margin_R: float = 1.3         # tree grows with R_min * margin_R ...
    margin_kappa: float = 0.5     # ... and kappa_max * margin_kappa, leaving slack for the correction
    close_after: int = 3          # failed expansions before a node is closed
    gate_ratio: float = 0.3       # attempt only if field distance <= gate_ratio * tau span
    finaliser: object = None      # defaults to finalise_modes
    clearance: object = None      # a coilflat.clearance.Clearance, or None
    max_length: float = float("inf")   # upper bound on wire length (state-cost construction)
    coast: bool = False           # also try P'' = 0 and P'' = the parent edge's value at every step
    edge_samples: int = 6         # points per edge kept for clearance tests


def plan_tree(root, target, lim=None, rng=None, par=None, K=1.0):
    """Grow a tree of tau-gauge states from `root` = (tau0, P0, dP0) until a
    branch can be finalised onto the segment field `target` (3-vector).

    Extension is closed-form propagation: a constant pseudo-control P'' = a
    over a step dtau (P quadratic on the edge), the order-3 analogue of FLASK's
    propagation primitive.  Several controls are tried per step and the best
    valid one kept.  Three kinds of step: aimed at the target field; aimed at
    a random field (spreads the tree over field space); aimed at a random
    state, extending the node nearest in straight-line distance.

    Returns (branch or None, stats).
    """
    lim = lim or Limits()
    par = par or PlanParams()
    if par.finaliser is None:
        par.finaliser = finalise_modes
    rng = rng or np.random.default_rng()
    t_start = time.perf_counter()
    tau0, P0, dP0 = root[:3]
    dirn = float(root[3]) if len(root) > 3 else 1.0
    grow = Limits(lim.R_min * par.margin_R, lim.R_max, lim.kappa_max * par.margin_kappa)
    fails = [0]
    clr = par.clearance
    epts = [None]                 # per node: (points, arc lengths, taus) of the edge leading to it
    accs = [np.zeros(2)]          # per node: P'' of the edge leading to it
    width = clr.window(grow.R_min) if clr is not None else 0.0
    x0 = position(np.array([tau0]), np.asarray(P0, float)[None, :])[0]
    root_bt = boundary_terms(x0)

    taus = [tau0]; Ps = [np.array(P0, float)]; dPs = [np.array(dP0, float)]
    Ys = [np.zeros(2)]; betas = [0.0]; Ls = [0.0]; parents = [-1]
    pos = [x0]
    fields = [np.zeros(3)]
    fdist = [float(np.linalg.norm(target))]
    stats = dict(nodes=1, edges_tried=0, edges_valid=0, attempts=0, best_field_distance=fdist[0],
                 clearance_rejected_edges=0, clearance_rejected_final=0, clearance_pair_tests=0)

    def branch_to(i):
        idx = []
        while i >= 0:
            idx.append(i)
            i = parents[i]
        idx = idx[::-1]
        return TauBranch([taus[j] for j in idx], [Ps[j] for j in idx], [dPs[j] for j in idx])

    def children(a):
        """Valid propagations from node a: list of (tau, P, dP, Y, beta, L, x, field)."""
        out = []
        fixed = [np.zeros(2), accs[a]] if par.coast else []
        for c in range(par.n_controls + len(fixed)):
            dt = dirn * rng.uniform(*par.dtau)
            tb = taus[a] + dt
            if tb > par.tau_max or tb < par.tau_min:
                continue
            if c < len(fixed):
                acc = fixed[c]
            else:
                mag = np.exp(rng.uniform(np.log(par.acc[0]), np.log(par.acc[1])))
                ang = rng.uniform(0, 2 * np.pi)
                acc = mag * np.array([np.cos(ang), np.sin(ang)])
            Pb = Ps[a] + dPs[a] * dt + 0.5 * acc * dt * dt
            dPb = dPs[a] + acc * dt
            stats["edges_tried"] += 1
            if np.linalg.norm(Pb) > par.rho_max:
                continue
            edge = TauBranch([taus[a], tb], [Ps[a], Pb], [dPs[a], dPb])
            if not edge.limits_ok(grow):
                continue
            beta_e, L_e = edge.axial_and_length(K)
            if np.isfinite(par.max_length):
                # accumulated length plus the proven lower bound on what is still needed
                Yb = Ys[a] + edge.Y_increment()
                xe = position(np.array([tb]), Pb[None, :])[0]
                de = boundary_terms(xe) - root_bt
                fe = np.array([K * Yb[1] - K * de[0], -K * Yb[0] + K * de[1], betas[a] + beta_e])
                if Ls[a] + L_e + lim.R_min ** 2 * np.linalg.norm(fe - target) / K > par.max_length:
                    stats["length_pruned"] = stats.get("length_pruned", 0) + 1
                    continue
            samp = None
            if clr is not None:
                ts = np.linspace(taus[a], tb, par.edge_samples + 1)[1:]
                xs = edge.wire(ts, order=0)[:, :, 0]
                arcs = Ls[a] + L_e * np.arange(1, par.edge_samples + 1) / par.edge_samples
                ok = clr.points_ok(xs, arcs)
                j = a
                while ok and j > 0 and abs(taus[j] - ts[0]) <= width + abs(taus[j] - taus[parents[j]]):
                    py, ay, ty = epts[j]
                    ok, n = clr.pairs_ok(xs, arcs, ts, py, ay, ty, width)
                    stats["clearance_pair_tests"] += n
                    j = parents[j]
                if not ok:
                    stats["clearance_rejected_edges"] += 1
                    continue
                samp = (xs, arcs, ts)
            stats["edges_valid"] += 1
            Y = Ys[a] + edge.Y_increment()
            xb = position(np.array([tb]), Pb[None, :])[0]
            d = boundary_terms(xb) - root_bt
            f = np.array([K * Y[1] - K * d[0], -K * Y[0] + K * d[1], betas[a] + beta_e])
            out.append((tb, Pb, dPb, Y, betas[a] + beta_e, Ls[a] + L_e, xb, f, samp, acc))
        return out

    while stats["nodes"] < par.max_nodes and time.perf_counter() - t_start < par.time_limit:
        ta = np.array(taus)
        room = (par.tau_max - ta) if dirn > 0 else (ta - par.tau_min)
        open_idx = np.where((room > par.dtau[0]) & (np.array(fails) < par.close_after))[0]
        if len(open_idx) == 0:
            break
        u = rng.random()
        if u < par.greedy + par.field_rrt:
            # field-space step.  Goal step: aim at the target field.  Otherwise
            # aim at a random field in the box reached so far (plus a margin),
            # which spreads the tree over field space.
            F = np.array(fields)[open_idx]
            if u < par.greedy:
                aim = target
                near = np.argsort(np.linalg.norm(F - aim, axis=1))[: par.top_k]
                a = int(open_idx[rng.choice(near)])
            else:
                allF = np.array(fields)
                lo, hi = np.minimum(allF.min(axis=0), target), np.maximum(allF.max(axis=0), target)
                pad = 0.2 * (hi - lo) + 0.05
                aim = rng.uniform(lo - pad, hi + pad)
                a = int(open_idx[np.argmin(np.linalg.norm(F - aim, axis=1))])
            ch = children(a)
            if not ch:
                fails[a] += 1
                continue
            best = min(ch, key=lambda c: np.linalg.norm(c[7] - aim))
        else:
            ts = rng.uniform(tau0, par.tau_max) if dirn > 0 else rng.uniform(par.tau_min, tau0)
            ang = rng.uniform(0, 2 * np.pi)
            Psamp = par.rho_max * np.sqrt(rng.random()) * np.array([np.cos(ang), np.sin(ang)])
            cand = open_idx[(ts - ta[open_idx]) * dirn > 0]
            if len(cand) == 0:
                continue
            xs = position(np.array([ts]), Psamp[None, :])[0]
            a = int(cand[np.argmin(np.linalg.norm(np.array(pos)[cand] - xs, axis=1))])
            ch = children(a)
            if not ch:
                fails[a] += 1
                continue
            best = min(ch, key=lambda c: np.linalg.norm(c[6] - xs))
        tb, Pb, dPb, Y, beta, L, xb, f, samp, acc_b = best
        epts.append(samp)
        accs.append(acc_b)
        taus.append(tb); Ps.append(Pb); dPs.append(dPb); Ys.append(Y)
        betas.append(beta); Ls.append(L); parents.append(a); pos.append(xb); fields.append(f)
        fails.append(0)
        fdist.append(float(np.linalg.norm(f - target)))
        i = len(taus) - 1
        stats["nodes"] = i + 1
        stats["best_field_distance"] = min(stats["best_field_distance"], fdist[-1])
        if (fdist[-1] < par.attempt_radius and fdist[-1] <= par.gate_ratio * max(abs(tb - tau0), Ls[-1] / 8.0)
                and stats["attempts"] < par.max_attempts):
            stats["attempts"] += 1
            out = par.finaliser(branch_to(i), target, lim, K)
            if out is not None and clr is not None:
                ok, why, n = clr.branch_ok(out)
                stats["clearance_pair_tests"] += n
                if not ok:
                    stats["clearance_rejected_final"] += 1
                    out = None
            if out is not None and out.axial_and_length(K)[1] > par.max_length:
                stats["length_rejected_final"] = stats.get("length_rejected_final", 0) + 1
                out = None
            if out is not None:
                stats["seconds"] = time.perf_counter() - t_start
                stats["knots"] = len(out.taus)
                stats["length_before_correction"] = Ls[i]
                return out, stats
    stats["seconds"] = time.perf_counter() - t_start
    if par.keep_tree:
        stats["tree"] = dict(tau=np.array(taus), P=np.array(Ps), field=np.array(fields),
                             L=np.array(Ls), pos=np.array(pos), dP=np.array(dPs),
                             parent=np.array(parents), fdist=np.array(fdist))
    return None, stats


def plan_restarts(root, target, lim=None, rng=None, par=None, K=1.0,
                  total_time=30.0, nodes_per_tree=1500):
    """Run plan_tree repeatedly with small trees until one succeeds or the
    time budget is spent.  Successes tend to come early or not at all, so
    several small trees beat one large one.  Returns (branch or None, stats)."""
    import copy
    rng = rng or np.random.default_rng()
    par = copy.copy(par) if par is not None else PlanParams()
    par.max_nodes = nodes_per_tree
    t0 = time.perf_counter()
    total = dict(trees=0, nodes=0, edges_tried=0, edges_valid=0, attempts=0,
                 best_field_distance=np.inf)
    while True:
        left = total_time - (time.perf_counter() - t0)
        if left <= 0:
            break
        par.time_limit = left
        br, st = plan_tree(root, target, lim=lim, rng=rng, par=par, K=K)
        total["trees"] += 1
        for k in ("nodes", "edges_tried", "edges_valid", "attempts", "clearance_rejected_edges",
                  "clearance_rejected_final", "clearance_pair_tests"):
            total[k] = total.get(k, 0) + st[k]
        total["best_field_distance"] = min(total["best_field_distance"], st["best_field_distance"])
        if br is not None:
            total["knots"] = st["knots"]
            total["seconds"] = time.perf_counter() - t0
            return br, total
    total["seconds"] = time.perf_counter() - t0
    return None, total
