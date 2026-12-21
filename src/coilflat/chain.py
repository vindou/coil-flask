"""Chained tree planner (Phase 3, P1): branches in several charts joined by junctions.

A node is a tau-gauge state in some chart.  An extension either propagates in
the node's chart (constant P'' over a step in tau, as in planner.plan_tree) or
switches chart at the node through junction.choose_chart and takes its first
step there.  A switch adds a zero-length junction node: same world point and
tangent, new chart.  Fields, length and positions are kept in world
coordinates, so pieces in different charts simply add.

A finished design is a list of pieces [(Chart, TauBranch), ...] in order of
travel.
"""
import time
from dataclasses import dataclass

import numpy as np

from . import junction as jn
from . import steer as steer_mod
from .planner import TauBranch, Limits, wire_from_P, apply_modes, FINAL_SAMPLES


@dataclass
class ChainParams:
    rho_max: float = 1.5            # |P| bound inside a chart (stay away from its equator)
    n_controls: int = 6
    greedy: float = 0.3             # step aimed at the target field
    field_rrt: float = 0.4          # step aimed at a random field
    p_switch: float = 0.15          # chance that an expansion first changes chart
    switch_R_min: float = 0.8       # do not switch at nodes this close to A (P0: dead ends)
    max_pieces: int = 4
    top_k: int = 8
    attempt_radius: float = 0.12
    gate_per_length: float = 0.06   # attempt only if field distance <= this * wire length
    max_nodes: int = 1500
    max_attempts: int = 60
    time_limit: float = 20.0
    margin_R: float = 1.3
    margin_kappa: float = 0.5
    close_after: int = 3
    n_candidates: int = 32          # charts tried per switch
    keep_tree: bool = False
    clearance: object = None        # a ChainClearance, or None: clearance tests while the tree grows
    edge_samples: int = 6
    lead_precheck: bool = False     # before the final correction, require the radial lead from the node to clear
    lead_min_radial: float = -2.0   # and the wire to end with at least this radial component of its tangent
    accept: object = None           # optional extra test on a finished design: pieces -> bool
    finaliser: str = "shoot"       # "shoot" (controls of every edge) or "modes" (smooth modes per piece)
    grow_R_max: float = 3.0         # the tree stays in a working region around A
    steer: bool = False             # Q2: try a linear-steering edge (coilflat.steer) that lands the field exactly
    steer_radius: float = 0.3       # ... from new nodes whose field is within this of the target
    steer_extents: tuple = (0.12, 0.2, 0.3, 0.45, 0.65, 0.9, 1.3)   # relative extents in tau scanned per node
    steer_knots: int = 6
    max_steers: int = 4000          # connections solved per tree
    shoot_fallback: bool = True     # keep the shooting attempt as well
    finish: str = "free"            # R4: how a steering finish ends the wire: "free" (any end state, Phase 4),
                                    # "radial" (end tangent radial and outward: the lead needs no bend), or
                                    # "terminal" (end at the world state par.terminal = (point, unit tangent))
    terminal: object = None
    terminal_shoot: object = None   # optional (spec, accs) -> pieces or None: closes a branch onto the terminal by multiple shooting
    terminal_reach: float = 0.9     # finishing onto the terminal is tried from nodes this close to it ...
    terminal_field: float = 0.6     # ... whose field is within this of the target
    terminal_bias: float = 0.5      # share of position-aimed expansions aimed at the terminal
    finish_gate: object = None      # optional world point -> bool: finish attempts only from nodes it accepts (R5)
    finish_charts: int = 10         # charts tried per finishing attempt in "radial" and "terminal" modes
    steer_mode: str = "two-stage"   # R3: "two-stage" (Phase 4), "joint", or "reweighted" (joint, then curvature-weighted rounds)
    steer_rounds: int = 4           # reweighted rounds per connection in "reweighted" mode
    p_steer_edge: float = 0.0       # R3: chance that a field-aimed expansion is re-solved by steering onto the sampled state
    steer_edge_kind: str = "free"   # "free": a steering edge with a free end whose field step points at the aim;
                                    # "state": land on the sampled child's state with its field moved toward the aim
    steer_edge_step: float = 0.15   # "free": largest field step of one steering edge
    steer_edge_frac: float = 0.3    # "state": the field is moved by at most this fraction of the sampled edge's own field
    steer_edge_knots: int = 5
    steer_edge_kappa: float = 0.8   # bend margin of a steering edge (the tree's own edges use margin_kappa = 0.5,
                                    # which rejects nearly every steering edge)
    aim_radius: float = 2.0         # random field aims: ball of this many max(|target|, 0.15) around the target


GC = 2.0 / np.sqrt(3.0)             # |grad tau| <= GC / R^2 (PROGRESS.md M7)


@dataclass
class ChainClearance:
    """Clearance for chained wire.

    obstacles: callables, world points (N, 3) -> distances (N,), for fixed
    edges with a closed-form distance (a state constraint, applied per point).
    Wire against its own earlier wire: pairs in the same chart are pruned by
    the tau window, which is exact; pairs in different charts have no such
    bound and are all tested in world coordinates."""
    D: float = 0.10
    skip: float = 0.30
    obstacles: tuple = ()
    grow_factor: float = 1.3        # the tree keeps this much more than D, leaving room for the final correction

    def window(self, R0, D):
        return GC / (R0 - D / 2) ** 2 * D

    def points_ok(self, xw, arc, D):
        far = arc > self.skip
        if not far.any():
            return True
        return all(np.all(ob(xw[far]) >= D) for ob in self.obstacles)

    def pairs_ok(self, x, arc, tau, chart_id, y, arc_y, tau_y, chart_y, D, width):
        """New world points against earlier ones.  Returns (ok, pairs tested)."""
        m = np.abs(arc[:, None] - arc_y[None, :]) > self.skip
        if chart_id == chart_y:
            m &= np.abs(tau[:, None] - tau_y[None, :]) <= width
        n = int(m.sum())
        if n == 0:
            return True, 0
        d2 = ((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=2)
        return (not np.any(m & (d2 < D * D))), n

    def pieces_ok(self, pieces, per_interval=30, D=None):
        """The same tests on a finished chain.  Returns (ok, reason, pairs tested)."""
        D = self.D if D is None else D
        samp, arc0 = [], 0.0
        R0 = np.inf
        for c, b in pieces:
            ts = b.sample_taus(per_interval)
            xw = c.to_world(b.wire(ts, order=0)[:, :, 0])
            arc = arc0 + np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xw, axis=0), axis=1))])
            arc0 = arc[-1]
            samp.append((xw, arc, ts, id(c)))
            R0 = min(R0, np.linalg.norm(xw, axis=1).min())
        for xw, arc, ts, cid in samp:
            if not self.points_ok(xw, arc, D):
                return False, "wire-loop", 0
        width = self.window(R0, D)
        n_tot = 0
        for i in range(len(samp)):
            for j in range(i + 1):
                ok, n = self.pairs_ok(samp[i][0], samp[i][1], samp[i][2], samp[i][3],
                                      samp[j][0], samp[j][1], samp[j][2], samp[j][3], D, width)
                n_tot += n
                if not ok:
                    return False, "wire-wire", n_tot
        return True, "", n_tot


def lead_clear(pieces, D, skip=0.30, obstacles=(), lead_to=6.0, per_interval=12):
    """Does the radial lead from the end of the chain clear the chain and the obstacles by D?"""
    pts = chain_points(pieces, per_interval=per_interval)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    end = pts[-1]
    Re = np.linalg.norm(end)
    e = end / Re
    body = pts[arc < arc[-1] - skip]
    if len(body):
        along = body @ e
        perp = np.linalg.norm(body - along[:, None] * e[None, :], axis=1)
        if np.where(along >= Re, perp, np.linalg.norm(body - end, axis=1)).min() < D:
            return False
    s = np.linspace(Re, lead_to, 120)[:, None] * e[None, :]
    return all(np.all(ob(s) >= D) for ob in obstacles)


def end_radial_component(pieces):
    """Radial component of the unit tangent at the end of the chain (1 = straight outward)."""
    c, b = pieces[-1]
    x, t = world_state(c, b.taus[-1], b.P[-1], b.dP[-1], np.sign(b.taus[-1] - b.taus[0]))
    return float(t @ x / np.linalg.norm(x))


def world_state(chart, tau, P, dP, dirn):
    """World position and unit tangent (direction of travel) of a chart state."""
    rd = wire_from_P(np.array([tau]), np.stack([P, dP], axis=1)[None])
    x = chart.to_world(rd[0, :, 0])
    t = dirn * chart.to_world(rd[0, :, 1])
    return x, t / np.linalg.norm(t)


def refine(br, times=1):
    """Insert the midpoint of every knot interval; the curve is unchanged."""
    for _ in range(times):
        mid = 0.5 * (br.taus[:-1] + br.taus[1:])
        d = br.derivs(mid)
        n = 2 * len(br.taus) - 1
        t2, P2, d2 = np.empty(n), np.empty((n, 2)), np.empty((n, 2))
        t2[0::2], t2[1::2] = br.taus, mid
        P2[0::2], P2[1::2] = br.P, d[:, :, 0]
        d2[0::2], d2[1::2] = br.dP, d[:, :, 1]
        br = TauBranch(t2, P2, d2)
    return br


def chain_field(pieces, K=1.0):
    return sum(c.field_to_world(b.field(K)) for c, b in pieces)


def chain_length(pieces, K=1.0):
    return float(sum(b.axial_and_length(K)[1] for _, b in pieces))


def chain_points(pieces, per_interval=12):
    """World polyline of the whole chain, pieces joined."""
    pts = [c.to_world(b.wire(b.sample_taus(per_interval), order=0)[:, :, 0]) for c, b in pieces]
    return np.vstack([p[:-1] for p in pts[:-1]] + [pts[-1]])


def chain_limits_ok(pieces, lim, per_interval):
    return all(b.limits_ok(lim, per_interval=per_interval) for _, b in pieces)


def finalise_chain(pieces, target, lim, K=1.0, n_modes=3, iters=12, tol=1e-10, max_coef=1.0, min_knots=5,
                   weight_power=2.0, min_share=0.15):
    """Minimum-norm correction over smooth modes on every piece (each in its
    own chart) that puts the chain's world field on `target`.  Modes vanish
    with zero slope at both ends of each piece, so junctions are untouched.

    The norm is weighted: a piece's coefficients cost 1 / w^2 with
    w = (its length / the longest piece's length) ** weight_power, and pieces
    shorter than min_share of the longest take no correction.  With equal
    weights short pieces were asked to change as much as long ones and their
    curvature went into the hundreds (PROGRESS.md P1).

    Returns the corrected pieces if they meet the limits, else None."""
    work, dens = [], []
    for c, b in pieces:
        k = 0
        while len(b.taus) < min_knots:
            b = refine(b)
            k += 1
        work.append((c, b))
        dens.append(max(int(np.ceil(FINAL_SAMPLES / 2 ** k)), 12))
    m = len(work)
    coef = np.zeros((m, n_modes, 2))
    h = 1e-6
    lens = np.array([b.axial_and_length(K)[1] for _, b in work])
    share = lens / lens.max()
    w = np.where(share >= min_share, share ** weight_power, 0.0)
    W = np.repeat(w, n_modes * 2)
    for _ in range(iters):
        cur = [(c, apply_modes(b, coef[i])) for i, (c, b) in enumerate(work)]
        parts = [c.field_to_world(b.field(K)) for c, b in cur]
        f = sum(parts)
        if not np.all(np.isfinite(f)):
            return None
        res = target - f
        if np.linalg.norm(res) < tol:
            ok = all(b.limits_ok(lim, per_interval=d) for (_, b), d in zip(cur, dens))
            return cur if ok else None
        J = np.zeros((3, coef.size))
        col = 0
        for i, (c, b) in enumerate(work):
            for j in range(n_modes * 2):
                d = np.zeros(n_modes * 2)
                d[j] = h
                fi = c.field_to_world(apply_modes(b, coef[i] + d.reshape(n_modes, 2)).field(K))
                J[:, col] = (fi - parts[i]) / h
                col += 1
        coef = coef + (W * (np.linalg.pinv(J * W[None, :]) @ res)).reshape(coef.shape)
        if not np.all(np.isfinite(coef)) or np.abs(coef).max() > max_coef:
            return None
    return None


def plan_chain(root_chart, root, target, lim=None, rng=None, par=None, K=1.0):
    """Grow a chained tree from `root` = (tau0, P0, dP0, direction) in
    `root_chart` until a branch can be finalised onto the world field `target`.
    Returns (pieces or None, stats)."""
    lim = lim or Limits()
    par = par or ChainParams()
    rng = rng or np.random.default_rng()
    t_start = time.perf_counter()
    grow = Limits(lim.R_min * par.margin_R, min(lim.R_max, par.grow_R_max), lim.kappa_max * par.margin_kappa)
    target = np.asarray(target, float)
    aim_r = par.aim_radius * max(np.linalg.norm(target), 0.15)

    charts = [root_chart]
    N = dict(chart=[0], tau=[root[0]], P=[np.asarray(root[1], float)], dP=[np.asarray(root[2], float)],
             dirn=[float(root[3]) if len(root) > 3 else 1.0], parent=[-1], is_root=[True], pieces=[1],
             F=[np.zeros(3)], L=[0.0], fails=[0], acc=[np.zeros(2)], samp=[None])
    clr = par.clearance
    Dg = clr.D * clr.grow_factor if clr is not None else 0.0
    width = clr.window(grow.R_min, Dg) if clr is not None else 0.0
    x0, _ = world_state(root_chart, N["tau"][0], N["P"][0], N["dP"][0], N["dirn"][0])
    N["x"] = [x0]
    fdist = [float(np.linalg.norm(target))]
    stats = dict(nodes=1, edges_tried=0, edges_valid=0, attempts=0, switches_tried=0, switches_made=0,
                 best_field_distance=fdist[0])

    steered = [False]               # node reached through a steering edge (not constant-P'' edges: no shooting)

    def add(**kw):
        st = bool(kw.pop("steered", False)) or (kw["parent"] >= 0 and steered[kw["parent"]])
        steered.append(st)
        for k, v in kw.items():
            N[k].append(v)
        return len(N["tau"]) - 1

    def edge_clear(a, edge, Le, n_samples):
        """Clearance of a new edge from node a against the obstacles and its ancestors: (ok, samp)."""
        ch = charts[N["chart"][a]]
        ts = np.linspace(edge.taus[0], edge.taus[-1], n_samples + 1)[1:]
        xw = ch.to_world(edge.wire(ts, order=0)[:, :, 0])
        arcs = N["L"][a] + Le * np.arange(1, n_samples + 1) / n_samples
        ok = clr.points_ok(xw, arcs, Dg)
        j = a
        while ok and j > 0:
            sj = N["samp"][j]
            if sj is not None:
                ok, npairs = clr.pairs_ok(xw, arcs, ts, N["chart"][a], sj[0], sj[1], sj[2], sj[3], Dg, width)
                stats["clearance_pairs"] = stats.get("clearance_pairs", 0) + npairs
            j = N["parent"][j]
        return ok, (xw, arcs, ts, N["chart"][a])

    def steer_edge(a, child, aim):
        """Re-solve the sampled edge a -> child by steering: same end state, field
        moved toward the world field `aim` by at most par.steer_edge_step.
        Returns (interior node dicts, final node dict) or None."""
        ch = charts[N["chart"][a]]
        d = aim - child["F"]
        nd = np.linalg.norm(d)
        if nd < 1e-9:
            return None
        stats["steer_edges_tried"] = stats.get("steer_edges_tried", 0) + 1
        glim = Limits(grow.R_min, grow.R_max, lim.kappa_max * par.steer_edge_kappa)
        if par.steer_edge_kind == "state":
            step = par.steer_edge_frac * float(np.linalg.norm(child["F"] - N["F"][a]))
            Fnew = child["F"] + d * min(1.0, step / nd)
            kn = np.linspace(N["tau"][a], child["tau"], par.steer_edge_knots)
            br, _ = steer_mod.connect_best(kn, N["P"][a], N["dP"][a], ch.field_to_chart(Fnew - N["F"][a]), glim, P1=child["P"],
                                           dP1=child["dP"], K=K, rounds=par.steer_rounds, per_interval=12, rho_max=par.rho_max)
        else:
            d0 = aim - N["F"][a]
            n0 = np.linalg.norm(d0)
            if n0 < 1e-9:
                return None
            sx = rng.uniform(0.2, 0.9)
            t_end = N["tau"][a] * (1.0 + sx) if N["dirn"][a] > 0 else N["tau"][a] / (1.0 + sx)
            kn = np.linspace(N["tau"][a], t_end, par.steer_edge_knots)
            br, _ = steer_mod.connect_best(kn, N["P"][a], N["dP"][a], ch.field_to_chart(d0 * min(1.0, par.steer_edge_step / n0)), glim,
                                           K=K, rounds=par.steer_rounds, per_interval=12, rho_max=par.rho_max)
        if br is None:
            return None
        subs = [TauBranch(br.taus[k:k + 2], br.P[k:k + 2], br.dP[k:k + 2]) for k in range(len(kn) - 1)]
        Ls = np.cumsum([e.axial_and_length(K)[1] for e in subs])
        samp = None
        if clr is not None:
            ok, samp = edge_clear(a, br, Ls[-1], par.edge_samples * (len(kn) - 1))
            if not ok:
                stats["clearance_rejected_edges"] = stats.get("clearance_rejected_edges", 0) + 1
                return None
        Fs = N["F"][a] + np.cumsum([ch.field_to_world(e.field(K)) for e in subs], axis=0)
        nodes = []
        for k in range(1, len(kn)):
            xb, _ = world_state(ch, br.taus[k], br.P[k], br.dP[k], N["dirn"][a])
            nodes.append(dict(tau=float(br.taus[k]), P=br.P[k].copy(), dP=br.dP[k].copy(), F=Fs[k - 1], L=N["L"][a] + Ls[k - 1], x=xb,
                              acc=np.zeros(2), samp=samp if k == len(kn) - 1 else None))
        stats["steer_edges_made"] = stats.get("steer_edges_made", 0) + 1
        return nodes[:-1], nodes[-1]

    def children(a, extra_controls=()):
        """Valid propagations from node a in its chart."""
        ch = charts[N["chart"][a]]
        out = []
        ctrls = list(extra_controls)
        for c in range(par.n_controls + len(ctrls)):
            if c < len(ctrls):
                acc = ctrls[c]
                dt = N["dirn"][a] * N["tau"][a] * rng.uniform(0.08, 0.3)
            else:
                dt, acc = jn.sample_step(N["tau"][a], N["dirn"][a], rng)
            tb = N["tau"][a] + dt
            if tb <= 0.02:
                continue
            stats["edges_tried"] += 1
            Pb = N["P"][a] + N["dP"][a] * dt + 0.5 * acc * dt * dt
            if np.linalg.norm(Pb) > par.rho_max:
                continue
            dPb = N["dP"][a] + acc * dt
            edge = TauBranch([N["tau"][a], tb], [N["P"][a], Pb], [N["dP"][a], dPb])
            if not edge.limits_ok(grow):
                continue
            Le = edge.axial_and_length(K)[1]
            samp = None
            if clr is not None:
                ok, samp = edge_clear(a, edge, Le, par.edge_samples)
                if not ok:
                    stats["clearance_rejected_edges"] = stats.get("clearance_rejected_edges", 0) + 1
                    continue
            stats["edges_valid"] += 1
            fe = edge.field(K)
            xb, _ = world_state(ch, tb, Pb, dPb, N["dirn"][a])
            out.append(dict(tau=tb, P=Pb, dP=dPb, F=N["F"][a] + ch.field_to_world(fe), L=N["L"][a] + Le, x=xb, acc=acc, samp=samp))
        return out

    def pieces_to(i):
        idx = []
        while i >= 0:
            idx.append(i)
            i = N["parent"][i]
        idx = idx[::-1]
        out, cur = [], []
        for j in idx:
            if N["is_root"][j] and cur:
                if len(cur) >= 2:
                    out.append(cur)
                cur = []
            cur.append(j)
        if len(cur) >= 2:
            out.append(cur)
        return [(charts[N["chart"][g[0]]],
                 TauBranch([N["tau"][j] for j in g], [N["P"][j] for j in g], [N["dP"][j] for j in g])) for g in out]

    def spec_to(i):
        idx = []
        while i >= 0:
            idx.append(i)
            i = N["parent"][i]
        idx = idx[::-1]
        spec, accs = [], []
        for j in idx:
            if N["is_root"][j]:
                spec.append(dict(chart=charts[N["chart"][j]], dts=[]))
                if j == 0:
                    spec[0]["root"] = (N["tau"][0], N["P"][0], N["dP"][0], N["dirn"][0])
            else:
                spec[-1]["dts"].append(abs(N["tau"][j] - N["tau"][N["parent"][j]]))
                accs.append(N["acc"][j])
        spec = [s for s in spec if s["dts"] or "root" in s]
        return spec, np.array(accs, float).reshape(-1, 2)

    def try_switch(a):
        """Junction at node a: returns the index of a new junction node, or None."""
        stats["switches_tried"] += 1
        ch = charts[N["chart"][a]]
        x, t = world_state(ch, N["tau"][a], N["P"][a], N["dP"][a], N["dirn"][a])
        new, score, r = jn.choose_chart(x, t, rng, n_candidates=par.n_candidates, avoid_axis=ch.axis)
        if new is None or np.linalg.norm(r[1]) > par.rho_max:
            return None, None
        matched = None
        if not N["is_root"][a]:
            p = N["parent"][a]
            last = TauBranch([N["tau"][p], N["tau"][a]], [N["P"][p], N["P"][a]], [N["dP"][p], N["dP"][a]])
            try:
                matched = jn.matched_control(ch, last, new, r)
            except Exception:
                matched = None
        charts.append(new)
        j = add(chart=len(charts) - 1, tau=r[0], P=np.asarray(r[1]), dP=np.asarray(r[2]), dirn=r[3], parent=a,
                is_root=True, pieces=N["pieces"][a] + 1, F=N["F"][a], L=N["L"][a], fails=0, acc=np.zeros(2), x=N["x"][a], samp=None)
        fdist.append(fdist[a])
        return j, matched

    def steer_finish_world(i):
        """R4 finishes.  "radial": a last piece, in a chart where tau falls from node i,
        whose end slope P' is zero, i.e. whose end tangent is radial and outward, so the
        radial lead continues it with no bend and no field.  "terminal": a last piece
        that ends at the prescribed world state.  Both supply exactly the field still missing."""
        from .charts import Chart
        chn = charts[N["chart"][i]]
        x, t = world_state(chn, N["tau"][i], N["P"][i], N["dP"][i], N["dirn"][i])
        need = target - N["F"][i]
        base = pieces_to(i)

        def finish(c, br):
            out = base + [(c, br)]
            if par.accept is not None and not par.accept(out):
                stats["steer_rejected_by_accept"] = stats.get("steer_rejected_by_accept", 0) + 1
                return None
            return out

        if par.finish == "terminal":
            xT, tT = par.terminal
            stats["steer_tried"] = stats.get("steer_tried", 0) + 1
            res = {}

            def acc(c, br):
                res["out"] = finish(c, br)
                return res["out"] is not None

            c, br, info = steer_mod.connect_world(x, t, xT, tT, need, lim, rng, K=K, n_charts=par.finish_charts, first=chn,
                                                  rounds=par.steer_rounds, per_interval=FINAL_SAMPLES, accept=acc)
            if br is not None:
                stats["steer_valid"] = stats.get("steer_valid", 0) + 1
                return res["out"]
            return None
        # radial: charts in which tau falls at the node
        e = x / np.linalg.norm(x)
        cands = [chn] + [Chart(e + 0.9 * rng.normal(size=3)) for _ in range(3 * par.finish_charts)]
        used = 0
        for c in cands:
            if used >= par.finish_charts or stats.get("steer_tried", 0) >= par.max_steers:
                break
            try:
                r = c.root(x, t)
            except ValueError:
                continue
            if r[3] > 0 or r[4] < 0.05 or np.linalg.norm(r[1]) > par.rho_max:
                continue
            used += 1
            found = []
            for s in par.steer_extents:
                stats["steer_tried"] = stats.get("steer_tried", 0) + 1
                kn = np.linspace(r[0], r[0] / (1.0 + s), par.steer_knots)
                br, _ = steer_mod.connect_best(kn, np.asarray(r[1]), np.asarray(r[2]), c.field_to_chart(need), lim, dP1=np.zeros(2), K=K,
                                               rounds=par.steer_rounds, per_interval=FINAL_SAMPLES, rho_max=2.5)
                if br is not None:
                    found.append((br.axial_and_length(K)[1], br))
            stats["steer_valid"] = stats.get("steer_valid", 0) + len(found)
            for _, br in sorted(found, key=lambda v: v[0]):
                out = finish(c, br)
                if out is not None:
                    return out
        return None

    def steer_finish(i):
        """Linear steering from node i: a last stretch of wire in i's chart whose
        field is exactly what is still missing.  Scans several extents in tau,
        keeps those within the final limits, and returns the shortest design
        that passes par.accept (which is where the lead is checked)."""
        ch = charts[N["chart"][i]]
        if par.finish != "free":
            return steer_finish_world(i)
        fc = ch.field_to_chart(target - N["F"][i])
        cands = []
        for s in par.steer_extents:
            if stats.get("steer_tried", 0) >= par.max_steers:
                break
            t_end = N["tau"][i] * (1.0 + s) if N["dirn"][i] > 0 else N["tau"][i] / (1.0 + s)
            stats["steer_tried"] = stats.get("steer_tried", 0) + 1
            kn = np.linspace(N["tau"][i], t_end, par.steer_knots)
            if par.steer_mode == "reweighted":
                br, _ = steer_mod.connect_best(kn, N["P"][i], N["dP"][i], fc, lim, K=K, rounds=par.steer_rounds,
                                               per_interval=FINAL_SAMPLES, rho_max=2.5)
                if br is None:
                    continue
            else:
                fn = steer_mod.connect_joint if par.steer_mode == "joint" else steer_mod.connect
                br, info = fn(kn, N["P"][i], N["dP"][i], fc, K=K)
                if br is None or info["residual"] > 1e-8 or np.abs(br.P).max() > 2.5 or not br.limits_ok(lim, per_interval=FINAL_SAMPLES):
                    continue
            cands.append((br.axial_and_length(K)[1], br))
        stats["steer_valid"] = stats.get("steer_valid", 0) + len(cands)
        for _, br in sorted(cands, key=lambda c: c[0]):
            out = pieces_to(i)
            if out and not N["is_root"][i]:
                c0, b0 = out[-1]
                out[-1] = (c0, TauBranch(np.concatenate([b0.taus, br.taus[1:]]), np.vstack([b0.P, br.P[1:]]),
                                         np.vstack([b0.dP, br.dP[1:]])))
            else:
                out.append((ch, br))
            if par.accept is not None and not par.accept(out):
                stats["steer_rejected_by_accept"] = stats.get("steer_rejected_by_accept", 0) + 1
                continue
            return out
        return None

    if par.steer and (par.finish_gate is None or par.finish_gate(x0)):
        out = steer_finish(0)
        if out is not None:
            stats.update(seconds=time.perf_counter() - t_start, pieces=len(out), finished_by="steer-root")
            return out, stats

    while len(N["tau"]) < par.max_nodes and time.perf_counter() - t_start < par.time_limit:
        fails = np.array(N["fails"])
        open_idx = np.where(fails < par.close_after)[0]
        if len(open_idx) == 0:
            break
        u = rng.random()
        F = np.array(N["F"])[open_idx]
        aim = None
        if u < par.greedy:
            aim = target
            a = int(open_idx[rng.choice(np.argsort(np.linalg.norm(F - aim, axis=1))[: par.top_k])])
            key = lambda c: np.linalg.norm(c["F"] - aim)  # noqa: E731
        elif u < par.greedy + par.field_rrt:
            d = rng.normal(size=3)
            aim = target + aim_r * rng.random() ** (1 / 3) * d / np.linalg.norm(d)
            a = int(open_idx[np.argmin(np.linalg.norm(F - aim, axis=1))])
            key = lambda c: np.linalg.norm(c["F"] - aim)  # noqa: E731
        else:
            xs = rng.normal(size=3)
            xs *= rng.uniform(lim.R_min * par.margin_R, 2.5) / np.linalg.norm(xs)
            if par.finish == "terminal" and rng.random() < par.terminal_bias:
                xs = np.asarray(par.terminal[0]) + 0.3 * rng.normal(size=3)
            a = int(open_idx[np.argmin(np.linalg.norm(np.array(N["x"])[open_idx] - xs, axis=1))])
            key = lambda c: np.linalg.norm(c["x"] - xs)  # noqa: E731

        src, extra = a, ()
        if (rng.random() < par.p_switch and N["pieces"][a] < par.max_pieces
                and np.linalg.norm(N["x"][a]) >= par.switch_R_min and not N["is_root"][a]):
            j, matched = try_switch(a)
            if j is not None:
                src = j
                extra = (matched,) if matched is not None else ()
        ch_list = children(src, extra)
        if not ch_list:
            N["fails"][a] += 1
            if src != a:
                N["fails"][src] = par.close_after        # junction with no way on: close it
            continue
        best = min(ch_list, key=key)
        if src != a:
            stats["switches_made"] += 1
        made = None
        if par.p_steer_edge and aim is not None and rng.random() < par.p_steer_edge:
            made = steer_edge(src, best, aim)
        if made is not None:
            for nd_ in made[0]:
                src = add(chart=N["chart"][src], tau=nd_["tau"], P=nd_["P"], dP=nd_["dP"], dirn=N["dirn"][src], parent=src, is_root=False,
                          pieces=N["pieces"][src], F=nd_["F"], L=nd_["L"], fails=par.close_after, acc=nd_["acc"], x=nd_["x"], samp=None,
                          steered=True)
                fdist.append(float(np.linalg.norm(nd_["F"] - target)))
            best = made[1]
        i = add(chart=N["chart"][src], tau=best["tau"], P=best["P"], dP=best["dP"], dirn=N["dirn"][src], parent=src,
                is_root=False, pieces=N["pieces"][src], F=best["F"], L=best["L"], fails=0, acc=best["acc"], x=best["x"],
                samp=best["samp"], steered=made is not None)
        fdist.append(float(np.linalg.norm(best["F"] - target)))
        stats["nodes"] = i + 1
        stats["best_field_distance"] = min(stats["best_field_distance"], fdist[-1])
        if par.finish == "terminal":
            # near the terminal in space and in field: try to end there, by steering and then by multiple shooting
            if np.linalg.norm(best["x"] - par.terminal[0]) < par.terminal_reach and fdist[-1] < par.terminal_field:
                out = steer_finish(i) if par.steer else None
                how = "steer"
                if out is None and par.terminal_shoot is not None and not steered[i] and stats["attempts"] < par.max_attempts:
                    stats["attempts"] += 1
                    spec, accs = spec_to(i)
                    out = par.terminal_shoot(spec, accs)
                    how = "shoot"
                    if out is not None and par.accept is not None and not par.accept(out):
                        stats["rejected_by_accept"] = stats.get("rejected_by_accept", 0) + 1
                        out = None
                if out is not None:
                    stats.update(seconds=time.perf_counter() - t_start, pieces=len(out), finished_by=how)
                    return out, stats
            continue
        if par.steer and fdist[-1] < par.steer_radius and (par.finish_gate is None or par.finish_gate(best["x"])):
            out = steer_finish(i)
            if out is not None:
                stats.update(seconds=time.perf_counter() - t_start, pieces=len(out), finished_by="steer")
                return out, stats
        if (par.shoot_fallback and not steered[i] and fdist[-1] < par.attempt_radius and fdist[-1] <= par.gate_per_length * best["L"]
                and stats["attempts"] < par.max_attempts):
            if par.lead_precheck or par.lead_min_radial > -1.5:
                pre = pieces_to(i)
                bad = bool(pre) and end_radial_component(pre) < par.lead_min_radial
                if not bad and par.lead_precheck and pre and clr is not None:
                    bad = not lead_clear(pre, Dg, clr.skip, clr.obstacles)
                if bad or not pre:
                    stats["lead_skipped"] = stats.get("lead_skipped", 0) + 1
                    continue
            stats["attempts"] += 1
            spec, accs = spec_to(i)
            out = shoot(spec, accs, target, lim, K) if par.finaliser == "shoot" else finalise_chain(pieces_to(i), target, lim, K)
            if out is not None:
                out = [(c, b) for c, b in out if len(b.taus) >= 2]
                if par.accept is not None and not par.accept(out):
                    stats["rejected_by_accept"] = stats.get("rejected_by_accept", 0) + 1
                    out = None
            if out is not None:
                stats["seconds"] = time.perf_counter() - t_start
                stats["pieces"] = len(out)
                stats["finished_by"] = "shoot"
                return out, stats
    stats["seconds"] = time.perf_counter() - t_start
    if par.keep_tree:
        stats["tree"] = dict(F=np.array(N["F"]), x=np.array(N["x"]), L=np.array(N["L"]), pieces=np.array(N["pieces"]),
                             tau=np.array(N["tau"]), fails=np.array(N["fails"]), is_root=np.array(N["is_root"]))
    return None, stats


def plan_chain_restarts(root_chart, root, target, lim=None, rng=None, par=None, K=1.0, total_time=20.0):
    """Small trees until one succeeds or the time budget is spent."""
    import copy
    rng = rng or np.random.default_rng()
    par = copy.copy(par) if par is not None else ChainParams()
    t0 = time.perf_counter()
    total = dict(trees=0, nodes=0, attempts=0, switches_tried=0, switches_made=0, best_field_distance=np.inf)
    while True:
        left = total_time - (time.perf_counter() - t0)
        if left <= 0:
            break
        par.time_limit = left
        out, st = plan_chain(root_chart, root, target, lim=lim, rng=rng, par=par, K=K)
        total["trees"] += 1
        for k in ("nodes", "attempts", "switches_tried", "switches_made"):
            total[k] += st[k]
        for k in ("rejected_by_accept", "clearance_pairs", "clearance_rejected_edges", "edges_tried", "lead_skipped",
                  "steer_tried", "steer_valid", "steer_rejected_by_accept", "steer_edges_tried", "steer_edges_made"):
            total[k] = total.get(k, 0) + st.get(k, 0)
        total["best_field_distance"] = min(total["best_field_distance"], st["best_field_distance"])
        if out is not None:
            total["seconds"] = time.perf_counter() - t0
            total["pieces"] = len(out)
            total["finished_by"] = st.get("finished_by")
            return out, total
    total["seconds"] = time.perf_counter() - t0
    return None, total


# ------------------------------------------------------------ shooting

def rebuild(spec, accs):
    """Rebuild a chain from its controls.

    spec: list of pieces, each dict(chart, dts=[...]) plus, for the first piece
    only, root=(tau0, P0, dP0, direction).  accs: (n_edges, 2) constant P'' of
    every edge in order.  Each later piece starts from the root its chart
    assigns to the end state of the piece before, so junctions stay continuous
    in position and tangent whatever the controls are.
    Returns [(chart, TauBranch), ...] or None if the chain leaves a chart."""
    out = []
    k = 0
    tau, P, dP, dirn = spec[0]["root"]
    P, dP = np.asarray(P, float), np.asarray(dP, float)
    for n, pc in enumerate(spec):
        ch = pc["chart"]
        if n > 0:
            pch, pbr = out[-1]
            x, t = world_state(pch, pbr.taus[-1], pbr.P[-1], pbr.dP[-1], np.sign(pbr.taus[-1] - pbr.taus[0]))
            try:
                tau, P, dP, dirn, rate = ch.root(x, t)
            except ValueError:
                return None
            if rate <= 0 or not np.all(np.isfinite(dP)):
                return None
        taus, Ps, dPs = [tau], [P], [dP]
        for dt in pc["dts"]:
            a = accs[k]
            k += 1
            step = dirn * abs(dt)
            if taus[-1] + step <= 0.02:
                return None
            Ps.append(Ps[-1] + dPs[-1] * step + 0.5 * a * step * step)
            dPs.append(dPs[-1] + a * step)
            taus.append(taus[-1] + step)
        out.append((ch, TauBranch(taus, Ps, dPs)))
    return out


def shoot(spec, accs0, target, lim, K=1.0, iters=10, tol=1e-10, max_rel_change=3.0, rho_max=2.5):
    """Make the chain's world field exact by a minimum-norm change of every
    edge's control (Gauss-Newton, numerical Jacobian).  Controls are scaled by
    each edge's natural size 1 / tau^2, so the change is spread over the whole
    wire.  The end of the wire is free to move.  Returns the pieces if they
    meet the limits, else None."""
    base = rebuild(spec, accs0)
    if base is None:
        return None
    scale = np.concatenate([np.repeat((0.3 / np.minimum(np.abs(b.taus[:-1]), np.abs(b.taus[1:]))) ** 2, 1)
                            for _, b in base])[:, None] * np.ones((1, 2))
    p = np.zeros(accs0.size)
    S = scale.ravel()
    h = 1e-4
    for _ in range(iters):
        cur = rebuild(spec, accs0 + (p * S).reshape(-1, 2))
        if cur is None:
            return None
        f = chain_field(cur, K)
        if not np.all(np.isfinite(f)):
            return None
        res = target - f
        if np.linalg.norm(res) < tol:
            if any(np.abs(b.P).max() > rho_max for _, b in cur):
                return None
            return cur if all(b.limits_ok(lim, per_interval=FINAL_SAMPLES) for _, b in cur) else None
        J = np.zeros((3, p.size))
        for j in range(p.size):
            q = p.copy()
            q[j] += h
            pert = rebuild(spec, accs0 + (q * S).reshape(-1, 2))
            if pert is None:
                return None
            J[:, j] = (chain_field(pert, K) - f) / h
        p = p + np.linalg.pinv(J) @ res
        if not np.all(np.isfinite(p)) or np.abs(p).max() > max_rel_change * 60.0:
            return None
    return None
