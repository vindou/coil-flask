"""Multiple shooting on a chain of tau-gauge pieces (Phase 3, P6 and P7).

Every piece has its own start state (world position and tangent) and its own
edge controls (constant P'' per edge).  The start of the first piece is fixed.
Conditions: each piece ends where the next begins (position and tangent), the
piece fields add to the target, and, for a closed wire, the last piece ends at
a given state.  Curvature, distance from A and slope |P| beyond soft limits
are penalties that vanish inside them, so a solution inside the soft limits
meets the conditions exactly.  An optional length term turns the same
least-squares problem into a shortening step.

A change in one piece only touches that piece, so the numerical Jacobian costs
one piece evaluation per column.
"""
import time

import numpy as np

from . import chain as cn
from . import planner as pl


REF_LENGTH = 13.0     # the weight was tuned on closed coils of about this length


def soft_limits(lim, kappa=0.8, R_min=1.2, R_max=0.9, slope=2.5):
    return dict(kappa=kappa * lim.kappa_max, R_min=R_min * lim.R_min, R_max=R_max * lim.R_max, slope=slope)


def controls_from_pieces(pieces):
    """Step sizes and constant-P'' controls of each piece, and how far the
    pieces are from being exactly of that form (0 for planner output)."""
    dts, accs, misfit = [], [], 0.0
    for _, b in pieces:
        dt = np.diff(b.taus)
        a = np.diff(b.dP, axis=0) / dt[:, None]
        pred = b.P[:-1] + b.dP[:-1] * dt[:, None] + 0.5 * a * dt[:, None] ** 2
        misfit = max(misfit, float(np.abs(pred - b.P[1:]).max()))
        dts.append(np.abs(dt))
        accs.append(a)
    return dts, accs, misfit


def eval_piece(chart, x, tn, dts, accs, soft, K=1.0, samples=8):
    """(branch, end x, end tangent, world field, unit start tangent, penalties, length) or None."""
    tn = tn / np.linalg.norm(tn)
    try:
        tau, P, dP, dirn, rate = chart.root(x, tn)
    except ValueError:
        return None
    if rate <= 0 or not np.all(np.isfinite(dP)):
        return None
    taus, Ps, dPs = [tau], [np.asarray(P, float)], [np.asarray(dP, float)]
    for dt, a in zip(dts, accs):
        step = dirn * abs(dt)
        if taus[-1] + step <= 0.02:
            return None
        Ps.append(Ps[-1] + dPs[-1] * step + 0.5 * a * step * step)
        dPs.append(dPs[-1] + a * step)
        taus.append(taus[-1] + step)
    br = pl.TauBranch(taus, Ps, dPs)
    with np.errstate(all="ignore"):
        xe, te = cn.world_state(chart, br.taus[-1], br.P[-1], br.dP[-1], dirn)
        f = cn.chain_field([(chart, br)], K)
        rd = br.wire(br.sample_taus(samples), order=2)
        R = np.linalg.norm(rd[:, :, 0], axis=1)
        kw = pl.wire_speed_curvature(rd)[1]
        L = cn.chain_length([(chart, br)], K)
    pen = np.concatenate([np.maximum(0.0, kw - soft["kappa"]) / soft["kappa"],
                          np.maximum(0.0, soft["R_min"] - R), np.maximum(0.0, R - soft["R_max"]),
                          np.maximum(0.0, np.abs(br.P).ravel() - soft["slope"])])
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(xe)) and np.all(np.isfinite(te))
            and np.all(np.isfinite(pen)) and np.isfinite(L)):
        return None
    return br, xe, te, f, tn, pen, L


class Problem:
    """State of a multiple-shooting problem; solve() may be called repeatedly."""

    def __init__(self, pieces, target, lim, K=1.0, close_to=None, soft=None, weight=30.0, min_edges=3, free_span=True,
                 end_field=None):
        """min_edges: pieces with fewer edges have their edges halved (the wire
        is unchanged) so that there is something to optimise.  free_span: each
        piece's extent in tau is an unknown (all its steps scaled by exp(s));
        without it a piece can never end earlier than it was planned to."""
        self.charts = [c for c, _ in pieces]
        self.dts, self.acc0, self.misfit = controls_from_pieces(pieces)
        for i in range(len(pieces)):
            while len(self.dts[i]) < min_edges:
                self.dts[i] = np.repeat(self.dts[i] / 2.0, 2)
                self.acc0[i] = np.repeat(self.acc0[i], 2, axis=0)
        self.n = len(pieces)
        self.target = np.asarray(target, float)
        self.lim, self.K, self.weight = lim, K, weight
        self.soft = soft or soft_limits(lim)
        self.close_to = close_to
        self.end_field = end_field      # optional: (end x, end tangent) -> field added by what follows the wire (Q4: the lead's bend)
        self._end_cache = (None, None)
        self.V, self.S = [], []
        for i, (c, b) in enumerate(pieces):
            x, tn = cn.world_state(c, b.taus[0], b.P[0], b.dP[0], np.sign(b.taus[-1] - b.taus[0]))
            self.V.append(np.concatenate([x, tn, [0.0], np.zeros(2 * len(self.dts[i]))]))
            taus = b.taus[0] + np.sign(b.taus[-1] - b.taus[0]) * np.concatenate([[0.0], np.cumsum(self.dts[i])])
            self.S.append(np.repeat((0.3 / np.minimum(np.abs(taus[:-1]), np.abs(taus[1:]))) ** 2, 2))
        self.x0, self.t0 = self.V[0][:3].copy(), self.V[0][3:6].copy()
        first = 6 if free_span else 7
        self.free = [np.concatenate([np.arange(0 if i else 6, 6), np.arange(first, self.V[i].size)]).astype(int) for i in range(self.n)]
        self.cols = np.concatenate([[0], np.cumsum([f.size for f in self.free])])
        self.E = [self.ev(i, self.V[i]) for i in range(self.n)]

    def ev(self, i, v):
        x, tn = (self.x0, self.t0) if i == 0 else (v[:3], v[3:6])
        if abs(v[6]) > 3.0:
            return None
        a = self.acc0[i] + (v[7:] * self.S[i]).reshape(-1, 2)
        return eval_piece(self.charts[i], x, tn, self.dts[i] * np.exp(v[6]), a, self.soft, self.K)

    def conditions(self, V, E):
        f = sum(e[3] for e in E)
        if self.end_field is not None:
            if self._end_cache[0] is not E[-1]:
                self._end_cache = (E[-1], self.end_field(E[-1][1], E[-1][2]))
            f = f + self._end_cache[1]
        r = [self.target - f]
        for i in range(self.n - 1):
            r += [V[i + 1][:3] - E[i][1], E[i + 1][4] - E[i][2]]
        if self.close_to is not None:
            r += [self.close_to[0] - E[-1][1], self.close_to[1] - E[-1][2]]
        return np.concatenate(r)

    def residual(self, V, E, wL):
        c = self.conditions(V, E)
        parts = [self.weight * c] + [e[5] for e in E]
        if wL > 0:
            parts.append(np.array([wL * sum(e[6] for e in E)]))
        return np.concatenate(parts), c

    def pieces(self):
        return [(self.charts[i], self.E[i][0]) for i in range(self.n)]

    def length(self):
        return float(sum(e[6] for e in self.E))

    def hard_ok(self):
        return all(b.limits_ok(self.lim, per_interval=pl.FINAL_SAMPLES) for _, b in self.pieces())

    def solve(self, iters=300, tol=1e-9, time_limit=20.0, length_weight=0.0, info=None):
        """Levenberg-Marquardt.  With length_weight = 0: iterate until the
        conditions hold to tol and the hard limits are met (returns True).
        With length_weight > 0: run `iters` iterations of the weighted problem
        (conditions are then only approximately met; follow with a
        length_weight = 0 call)."""
        info = {} if info is None else info
        t_start = time.time()
        if any(e is None for e in self.E):
            info["why"] = "rebuild"
            return False
        V, E = self.V, self.E
        r, c = self.residual(V, E, length_weight)
        h, mu = 1e-6, 1e-2
        for it in range(iters):
            info["iterations"] = it
            info["residual"] = float(np.linalg.norm(c))
            if length_weight == 0 and np.linalg.norm(c) < tol:
                self.V, self.E = V, E
                if self.hard_ok():
                    info["why"] = "ok"
                    return True
                if not any(np.any(e[5] > 0) for e in E):
                    info["why"] = "limits"
                    return False
            if time.time() - t_start > time_limit:
                info["why"] = "time"
                self.V, self.E = V, E
                return False
            J = np.zeros((r.size, self.cols[-1]))
            for i in range(self.n):
                for k, j in enumerate(self.free[i]):
                    v = V[i].copy()
                    v[j] += h
                    e = self.ev(i, v)
                    if e is None:
                        info["why"] = "jacobian"
                        self.V, self.E = V, E
                        return False
                    rj, _ = self.residual(V[:i] + [v] + V[i + 1:], E[:i] + [e] + E[i + 1:], length_weight)
                    J[:, self.cols[i] + k] = (rj - r) / h
            g = J.T @ r
            H = J.T @ J
            d = np.maximum(np.diag(H), 1e-12)
            while True:
                step = -np.linalg.solve(H + mu * np.diag(d), g)
                Vn = []
                for i in range(self.n):
                    v = V[i].copy()
                    v[self.free[i]] += step[self.cols[i]:self.cols[i + 1]]
                    Vn.append(v)
                En = [self.ev(i, Vn[i]) for i in range(self.n)]
                if all(e is not None for e in En):
                    r2, c2 = self.residual(Vn, En, length_weight)
                    if np.linalg.norm(r2) < np.linalg.norm(r):
                        V, E, r, c = Vn, En, r2, c2
                        mu = max(mu / 4.0, 1e-12)
                        break
                mu *= 4.0
                if mu > 1e12:
                    info["why"] = "stalled"
                    self.V, self.E = V, E
                    return False
        self.V, self.E = V, E
        info["why"] = "iterations"
        return False

    def snapshot(self):
        return [v.copy() for v in self.V], list(self.E)

    def restore(self, snap):
        self.V, self.E = [v.copy() for v in snap[0]], list(snap[1])


def shorten(pieces, target, lim, K=1.0, close_to=None, soft=None, accept=None, length_weight=3.0,
            rounds=12, stage_iters=6, time_limit=30.0, min_gain=1e-3, info=None):
    """Shorten a finished chain, keeping field, junctions, ends and limits.

    Each round runs a few iterations with a length term, then restores the
    conditions exactly without it.  A round is kept if the result meets the
    hard limits and `accept(pieces)`, and is shorter; after a rejected round
    the length weight is halved.  Returns the best pieces found (the input,
    rebuilt, if no round was kept) or None if the input itself cannot be
    restored."""
    info = {} if info is None else info
    t_start = time.time()
    pb = Problem(pieces, target, lim, K=K, close_to=close_to, soft=soft)
    info["misfit"] = pb.misfit
    if not pb.solve(time_limit=time_limit / 3):
        info["why"] = "start"
        return None
    if accept is not None and not accept(pb.pieces()):
        info["why"] = "start-accept"
        return None
    best, best_L = pb.snapshot(), pb.length()
    info["length_start"] = best_L
    info["kept"] = info["rejected"] = 0
    w = length_weight * REF_LENGTH / best_L       # same pressure whatever the wire's length (see PROGRESS.md, P7)
    for _ in range(rounds):
        left = time_limit - (time.time() - t_start)
        if left <= 0:
            break
        pb.solve(iters=stage_iters, length_weight=w, time_limit=left / 2)
        ok = pb.solve(time_limit=max(0.5, left / 2)) and pb.length() < best_L and (accept is None or accept(pb.pieces()))
        if ok:
            gain = best_L - pb.length()
            best, best_L = pb.snapshot(), pb.length()
            info["kept"] += 1
            if gain < min_gain * best_L:
                break
        else:
            info["rejected"] += 1
            pb.restore(best)
            w *= 0.5
            if w < length_weight * REF_LENGTH / info["length_start"] / 16:
                break
    pb.restore(best)
    info["length_end"] = best_L
    info["why"] = "done"
    return pb.pieces()
