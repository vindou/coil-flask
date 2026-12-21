"""P6: closed coils found by search.

Task.  A field vector B at A.  The coil starts at a given point and tangent
and must return to them (closed, tangent-continuous), producing B exactly,
within the distance and bend limits.  The start is on the circle about A in
the plane normal to B whose own field would be |B| (radius 2 pi K / |B|), but
tilted, and the target is offset from that circle's field, so the circle
itself is not a solution.

Method.
  1. Build a chain round the axis: a randomised greedy builder with
     backtracking.  Each step tries several constant-P'' propagations in the
     current chart and keeps the one that advances the azimuth about the axis
     most while staying near the start's distance and height.  When the
     chart runs out (|P| large, or no valid step) it changes chart through the
     junction primitive.  A closed wire must turn back in every chart's tau,
     so several charts are always needed.
  2. When the chain has gone almost once round, close it by multiple
     shooting (shoot_multi): each piece gets its own start state, continuity
     at the junctions, closure at the start and the field are the conditions
     (6 per piece + 3), and bend, distance and slope outside soft limits are
     penalties in the same Levenberg-Marquardt problem.  Single shooting on
     the edge controls alone (shoot_closed, kept for the record) fails:
     PROGRESS.md, P6.
  3. Check the limits at 200 samples per knot interval and verify the field by
     Biot-Savart on the closed polyline at two resolutions.

Usage: python3 experiments/p6_closed.py [n_targets] [budget_seconds] [processes]
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # worker processes must not each start a thread pool

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import chain as cn  # noqa: E402
from coilflat import junction as jn  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.charts import Chart  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
K = 1.0
LIM = pl.Limits()
GROW = pl.Limits(R_min=0.65, R_max=3.0, kappa_max=5.0)


def make_task(rng):
    b = rng.normal(size=3)
    b /= np.linalg.norm(b)
    mag = rng.uniform(3.0, 5.0)
    a = 2 * np.pi * K / mag
    u = np.cross(b, rng.normal(size=3))
    u /= np.linalg.norm(u)
    x0 = a * u
    t0 = np.cross(b, u)
    tilt = np.deg2rad(rng.uniform(5, 15)) * rng.choice([-1, 1])
    t0 = np.cos(tilt) * t0 + np.sin(tilt) * b
    perp = np.cross(b, rng.normal(size=3))
    perp /= np.linalg.norm(perp)
    target = mag * (1 + rng.uniform(-0.08, 0.08)) * b + rng.uniform(0.05, 0.15) * mag * perp
    return dict(axis=b, radius=a, x0=x0, t0=t0, target=target, circle_field=mag * b)


def azimuth_step(x_prev, x_new, b):
    p, q = x_prev - (x_prev @ b) * b, x_new - (x_new @ b) * b
    return float(np.arctan2(np.cross(p, q) @ b, p @ q))


def build_chain(task, rng, max_edges=90, n_controls=8, time_limit=10.0):
    """Randomised greedy chain round the axis.  Returns (spec, accs, progress) or None."""
    t_start = time.perf_counter()
    b, a = task["axis"], task["radius"]
    x, t = task["x0"], task["t0"]
    ch, score, r = jn.choose_chart(x, t, rng, n_candidates=48)
    if ch is None:
        return None
    spec = [dict(chart=ch, dts=[], root=(r[0], np.asarray(r[1]), np.asarray(r[2]), r[3]))]
    accs = []
    state = dict(chart=ch, tau=r[0], P=np.asarray(r[1]), dP=np.asarray(r[2]), dirn=r[3], x=x, t=t)
    hist = []                       # (state before the edge, started a new piece?) for backtracking
    phi = 0.0
    backtracks = 0

    homing = False

    def candidates(st):
        out = []
        for _ in range(n_controls):
            dt, acc = jn.sample_step(st["tau"], st["dirn"], rng)
            tb = st["tau"] + dt
            if tb <= 0.02:
                continue
            Pb = st["P"] + st["dP"] * dt + 0.5 * acc * dt * dt
            if np.linalg.norm(Pb) > 1.5:
                continue
            dPb = st["dP"] + acc * dt
            e = pl.TauBranch([st["tau"], tb], [st["P"], Pb], [st["dP"], dPb])
            if not e.limits_ok(GROW):
                continue
            xb, tbw = cn.world_state(st["chart"], tb, Pb, dPb, st["dirn"])
            dphi = azimuth_step(st["x"], xb, b)
            if homing:
                # last stretch: head for the start point, arriving along the start tangent
                sc = -np.linalg.norm(xb - task["x0"]) - 0.3 * (1 - tbw @ task["t0"]) + 0.01 * rng.normal()
            else:
                sc = dphi - 1.5 * abs(np.linalg.norm(xb) - a) - 1.5 * abs(xb @ b) + 0.02 * rng.normal()
            out.append((sc, dict(chart=st["chart"], tau=tb, P=Pb, dP=dPb, dirn=st["dirn"], x=xb, t=tbw), abs(dt), acc, dphi))
        return out

    while len(accs) < max_edges and time.perf_counter() - t_start < time_limit:
        homing = phi >= 2 * np.pi - 0.8
        gap = np.linalg.norm(state["x"] - task["x0"])
        if homing and gap < 0.35:
            return spec, np.array(accs), phi
        if phi >= 2 * np.pi - 0.05:
            return (spec, np.array(accs), phi) if gap < 0.9 else None
        cands = candidates(state)
        new_piece = False
        if not cands or (not homing and max(c[4] for c in cands) <= 0):
            new, sc, r = jn.choose_chart(state["x"], state["t"], rng, n_candidates=64, avoid_axis=state["chart"].axis)
            if new is not None and np.linalg.norm(r[1]) <= 1.2:
                st2 = dict(chart=new, tau=r[0], P=np.asarray(r[1]), dP=np.asarray(r[2]), dirn=r[3], x=state["x"], t=state["t"])
                c2 = candidates(st2)
                if c2:
                    cands, new_piece = c2, True
        cands = [c for c in cands if c[4] > 0 or homing]
        if not cands:
            backtracks += 1
            if backtracks > 60 or not hist:
                return None
            for _ in range(min(3, len(hist))):
                state, was_new, dphi = hist.pop()
                accs.pop()
                spec[-1]["dts"].pop()
                phi -= dphi
                if was_new:
                    spec.pop()
            continue
        sc, st_new, dt, acc, dphi = max(cands, key=lambda c: c[0])
        hist.append((state, new_piece, dphi))
        if new_piece:
            spec.append(dict(chart=st_new["chart"], dts=[]))
        spec[-1]["dts"].append(dt)
        accs.append(acc)
        phi += dphi
        state = st_new
    return None


def closure_residual(pieces, task):
    f = cn.chain_field(pieces, K)
    c, br = pieces[-1]
    x, t = cn.world_state(c, br.taus[-1], br.P[-1], br.dP[-1], np.sign(br.taus[-1] - br.taus[0]))
    return np.concatenate([task["target"] - f, task["x0"] - x, task["t0"] - t])


def shoot_closed(spec, accs0, task, iters=120, tol=1e-9, time_limit=20.0, info=None):
    """Change every edge's control so that the field is the target and the end
    meets the start in position and tangent.  Levenberg-Marquardt on the
    underdetermined system (step = J^T (J J^T + mu I)^-1 r) with a numerical
    Jacobian.  The undamped minimum-norm step is hundreds of times too long
    for a chain of ten pieces (recorded in PROGRESS.md, P6)."""
    import time as _time
    t_start = _time.time()
    info = {} if info is None else info
    base = cn.rebuild(spec, accs0)
    if base is None:
        info["why"] = "rebuild"
        return None
    S = np.concatenate([np.repeat((0.3 / np.minimum(np.abs(b.taus[:-1]), np.abs(b.taus[1:]))) ** 2, 2) for _, b in base])
    p = np.zeros(accs0.size)
    h = 1e-5

    def res_at(q):
        pc = cn.rebuild(spec, accs0 + (q * S).reshape(-1, 2))
        if pc is None:
            return None, None
        r = closure_residual(pc, task)
        return (r, pc) if np.all(np.isfinite(r)) else (None, None)

    r, pc = res_at(p)
    if r is None:
        info["why"] = "rebuild"
        return None
    mu = 1.0
    for it in range(iters):
        info["iterations"] = it
        info["residual"] = float(np.linalg.norm(r))
        if np.linalg.norm(r) < tol:
            if any(np.abs(b.P).max() > 2.5 for _, b in pc):
                info["why"] = "slope"
                return None
            if not all(b.limits_ok(LIM, per_interval=pl.FINAL_SAMPLES) for _, b in pc):
                info["why"] = "limits"
                return None
            info["why"] = "closed"
            return pc
        if _time.time() - t_start > time_limit:
            info["why"] = "time"
            return None
        J = np.zeros((len(r), p.size))
        for j in range(p.size):
            q = p.copy()
            q[j] += h
            rj, _ = res_at(q)
            if rj is None:
                info["why"] = "jacobian"
                return None
            J[:, j] = -(rj - r) / h
        JJt = J @ J.T
        scale = np.trace(JJt) / len(r)
        while True:
            step = J.T @ np.linalg.solve(JJt + mu * scale * np.eye(len(r)), r)
            r2, pc2 = res_at(p + step)
            if r2 is not None and np.linalg.norm(r2) < np.linalg.norm(r):
                p, r, pc = p + step, r2, pc2
                mu = max(mu / 4.0, 1e-9)
                break
            mu *= 4.0
            if mu > 1e9:
                info["why"] = "stalled"
                return None
    info["why"] = "iterations"
    return None


SOFT = dict(kappa=7.0, R_min=0.65, R_max=6.0, slope=2.2)
PEN_SAMPLES = 8
CLOSE_SECONDS = float(os.environ.get("P6_CLOSE_SECONDS", 5.0))   # a closure that works takes 1-2 s


def _piece(chart, x, tn, dts, accs):
    """One piece from a world start state.  Returns (branch, end x, end
    tangent, world field, unit start tangent, penalties) or None.  The
    penalties are how far sampled curvature, distance and slope lie outside
    the soft limits (zero inside)."""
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
    xe, te = cn.world_state(chart, br.taus[-1], br.P[-1], br.dP[-1], dirn)
    f = cn.chain_field([(chart, br)], K)
    with np.errstate(all="ignore"):
        rd = br.wire(br.sample_taus(PEN_SAMPLES), order=2)
        R = np.linalg.norm(rd[:, :, 0], axis=1)
        kw = pl.wire_speed_curvature(rd)[1]
    pen = np.concatenate([np.maximum(0.0, kw - SOFT["kappa"]) / SOFT["kappa"],
                          np.maximum(0.0, SOFT["R_min"] - R), np.maximum(0.0, R - SOFT["R_max"]),
                          np.maximum(0.0, np.abs(br.P).ravel() - SOFT["slope"])])
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(xe)) and np.all(np.isfinite(te)) and np.all(np.isfinite(pen))):
        return None
    return br, xe, te, f, tn, pen


def shoot_multi(spec, accs0, task, iters=300, tol=1e-9, time_limit=20.0, weight=30.0, info=None):
    """Closure by multiple shooting.  Every piece has its own start state
    (world position and tangent) and its own edge controls; the unknowns are
    all of them except the start of the first piece, which is the task's.
    Conditions: each piece ends where the next starts (position, tangent), the
    last ends at the task's start, and the fields add up to the target.
    Sampled curvature, distance and slope outside soft limits enter the same
    least-squares problem as penalties that vanish inside the limits, so a
    solution within them satisfies the conditions exactly.
    Levenberg-Marquardt; a change in one piece only touches that piece, so
    the Jacobian costs one piece evaluation per column."""
    t_start = time.time()
    info = {} if info is None else info
    base = cn.rebuild(spec, accs0)
    if base is None:
        info["why"] = "rebuild"
        return None
    n = len(spec)
    charts = [pc["chart"] for pc in spec]
    dts = [list(pc["dts"]) for pc in spec]
    cnt = [len(d) for d in dts]
    off = np.concatenate([[0], np.cumsum(cnt)])
    S = [np.repeat((0.3 / np.minimum(np.abs(b.taus[:-1]), np.abs(b.taus[1:]))) ** 2, 2) for _, b in base]
    V = []
    for i, (c, b) in enumerate(base):
        x, tn = cn.world_state(c, b.taus[0], b.P[0], b.dP[0], np.sign(b.taus[-1] - b.taus[0]))
        V.append(np.concatenate([x, tn, np.zeros(2 * cnt[i])]))
    free = [np.arange(6 if i == 0 else 0, V[i].size) for i in range(n)]     # the first piece's start is fixed

    def ev(i, v):
        x, tn = (task["x0"], task["t0"]) if i == 0 else (v[:3], v[3:6])
        a = accs0[off[i]:off[i + 1]] + (v[6:] * S[i]).reshape(-1, 2)
        return _piece(charts[i], x, tn, dts[i], a)

    def conditions(Vs, Es):
        r = [task["target"] - sum(e[3] for e in Es)]
        for i in range(n):
            # the last piece ends at the task's start (a closed coil) or, when given, at a separate end state (R4)
            nx, nt = (task.get("x_end", task["x0"]), task.get("t_end", task["t0"])) if i == n - 1 else (Vs[i + 1][:3], Es[i + 1][4])
            r += [nx - Es[i][1], nt - Es[i][2]]
        return np.concatenate(r)

    def residual(Vs, Es):
        c = conditions(Vs, Es)
        return np.concatenate([weight * c] + [e[5] for e in Es]), c

    E = [ev(i, V[i]) for i in range(n)]
    if any(e is None for e in E):
        info["why"] = "rebuild"
        return None
    r, c = residual(V, E)
    cols = np.concatenate([[0], np.cumsum([f.size for f in free])])
    h = 1e-6
    mu = 1e-2
    for it in range(iters):
        info["iterations"] = it
        info["residual"] = float(np.linalg.norm(c))
        info["penalty"] = float(np.linalg.norm(r[c.size:]))
        if np.linalg.norm(c) < tol:
            pieces = [(charts[i], E[i][0]) for i in range(n)]
            info["pieces"] = pieces
            if all(b.limits_ok(LIM, per_interval=pl.FINAL_SAMPLES) for _, b in pieces):
                info["why"] = "closed"
                return pieces
            if info["penalty"] == 0.0:
                info["why"] = "limits"          # inside the soft limits at the penalty samples, outside the hard ones between them
                return None
        if time.time() - t_start > time_limit:
            info["why"] = "time"
            return None
        J = np.zeros((r.size, cols[-1]))
        for i in range(n):
            for k, j in enumerate(free[i]):
                v = V[i].copy()
                v[j] += h
                e = ev(i, v)
                if e is None:
                    info["why"] = "jacobian"
                    return None
                rj, _ = residual(V[:i] + [v] + V[i + 1:], E[:i] + [e] + E[i + 1:])
                J[:, cols[i] + k] = (rj - r) / h
        g = J.T @ r
        H = J.T @ J
        d = np.maximum(np.diag(H), 1e-12)
        while True:
            step = -np.linalg.solve(H + mu * np.diag(d), g)
            Vn = []
            for i in range(n):
                v = V[i].copy()
                v[free[i]] += step[cols[i]:cols[i + 1]]
                Vn.append(v)
            En = [ev(i, Vn[i]) for i in range(n)]
            if all(e is not None for e in En):
                r2, c2 = residual(Vn, En)
                if np.linalg.norm(r2) < np.linalg.norm(r):
                    V, E, r, c = Vn, En, r2, c2
                    mu = max(mu / 4.0, 1e-12)
                    break
            mu *= 4.0
            if mu > 1e12:
                info["why"] = "stalled"
                return None
    info["why"] = "iterations"
    return None


def closed_points(pieces, per):
    return cn.chain_points(pieces, per_interval=per)


def verify(pieces, task):
    f = []
    for n in (200, 400):
        p = closed_points(pieces, n)
        f.append(cf.segment_field(p[:-1], p[1:], K=K).sum(axis=0))
    fx = (4 * f[1] - f[0]) / 3
    c, br = pieces[-1]
    xe, te = cn.world_state(c, br.taus[-1], br.P[-1], br.dP[-1], np.sign(br.taus[-1] - br.taus[0]))
    geo = [b.geometry_summary(per_interval=200) for _, b in pieces]
    gaps = []
    for (c1, b1), (c2, b2) in zip(pieces[:-1], pieces[1:]):
        x1, t1 = cn.world_state(c1, b1.taus[-1], b1.P[-1], b1.dP[-1], np.sign(b1.taus[-1] - b1.taus[0]))
        x2, t2 = cn.world_state(c2, b2.taus[0], b2.P[0], b2.dP[0], np.sign(b2.taus[-1] - b2.taus[0]))
        gaps.append((float(np.linalg.norm(x1 - x2)), float(np.degrees(np.arccos(np.clip(t1 @ t2, -1, 1))))))
    pts = closed_points(pieces, 30)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
    sep = np.abs(arc[:, None] - arc[None, :])
    sep = np.minimum(sep, arc[-1] - sep)                       # closed curve: distance along the wire either way
    far = sep > 0.30
    return dict(error_n=float(np.linalg.norm(f[0] - task["target"])), error_2n=float(np.linalg.norm(f[1] - task["target"])),
                error_extrap=float(np.linalg.norm(fx - task["target"])),
                closure_gap=float(np.linalg.norm(xe - task["x0"])),
                closure_angle=float(np.degrees(np.arccos(np.clip(te @ task["t0"], -1, 1)))),
                junction_gaps=[g[0] for g in gaps], junction_angles=[g[1] for g in gaps],
                R_min=float(min(g[0] for g in geo)), R_max=float(max(g[1] for g in geo)),
                max_curvature=float(max(g[2] for g in geo)), length=cn.chain_length(pieces, K),
                min_self_distance=float(np.sqrt(d2[far].min())) if far.any() else None)


def run_one(args):
    idx, budget = args
    rng = np.random.default_rng(9000 + idx)
    task = make_task(rng)
    t0 = time.perf_counter()
    st = dict(chains=0, closures=0)
    pieces = None
    while time.perf_counter() - t0 < budget and pieces is None:
        out = build_chain(task, rng, time_limit=min(10.0, budget - (time.perf_counter() - t0)))
        if out is None:
            continue
        st["chains"] += 1
        spec, accs, phi = out
        st["closures"] += 1
        info = {}
        pieces = shoot_multi(spec, accs, task, info=info, time_limit=min(CLOSE_SECONDS, max(1.0, budget - (time.perf_counter() - t0))))
        st.setdefault("outcomes", []).append(info.get("why"))
        st["closure_iterations"] = info.get("iterations")
        if pieces is not None:
            st["start_pieces"], st["start_edges"] = len(spec), int(len(accs))
            start = cn.rebuild(spec, accs)
            r0 = closure_residual(start, task)
            st["start_gaps"] = [float(np.linalg.norm(r0[:3])), float(np.linalg.norm(r0[3:6])), float(np.linalg.norm(r0[6:]))]
            st["start_geometry"] = [dict(axis=c.axis.tolist(), points=np.round(c.to_world(b.wire(b.sample_taus(8), order=0)[:, :, 0]), 4).tolist())
                                    for c, b in start]
    rec = dict(idx=idx, solved=pieces is not None, seconds=time.perf_counter() - t0, **st,
               target=task["target"].tolist(), axis=task["axis"].tolist(), radius=task["radius"],
               circle_length=2 * np.pi * task["radius"],
               offset=float(np.linalg.norm(task["target"] - task["circle_field"])),
               tilt_deg=float(np.degrees(np.arcsin(np.clip(task["t0"] @ task["axis"], -1, 1)))))
    if pieces is not None:
        rec.update(verify(pieces, task))
        rec["n_pieces"] = len(pieces)
        rec["geometry"] = [dict(axis=c.axis.tolist(), points=np.round(c.to_world(b.wire(b.sample_taus(8), order=0)[:, :, 0]), 4).tolist())
                           for c, b in pieces]
        rec["start"] = [task["x0"].tolist(), task["t0"].tolist()]
        rec["length_bound"] = float(rec["R_min"] ** 2 * np.linalg.norm(task["target"]) / K)
    return rec


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    from multiprocessing import Pool
    with Pool(procs) as pool:
        recs = pool.map(run_one, [(i, budget) for i in range(n)], chunksize=1)
    os.makedirs(RES, exist_ok=True)
    json.dump(dict(budget=budget, records=recs), open(os.path.join(RES, "p6_closed.json"), "w"))
    s = [r for r in recs if r["solved"]]
    print(f"closed coils: solved {len(s)}/{n} in {budget:.0f} s each; chains built {sum(r['chains'] for r in recs)}, closure attempts {sum(r['closures'] for r in recs)}")
    for r in recs:
        if r["solved"]:
            print(f"  {r['idx']:2d}: {r['seconds']:5.1f} s, {r['n_pieces']} pieces, length {r['length']:.2f} (circle {r['circle_length']:.2f}), "
                  f"curvature {r['max_curvature']:.2f}, R {r['R_min']:.2f}-{r['R_max']:.2f}, field error raw {r['error_2n']:.1e} extrap {r['error_extrap']:.1e}, "
                  f"closure gap {r['closure_gap']:.0e} angle {r['closure_angle']:.1e}, worst junction gap {max(r['junction_gaps'] or [0]):.0e}, "
                  f"min self distance {r['min_self_distance']:.2f}")
        else:
            print(f"  {r['idx']:2d}: not solved; chains {r['chains']}, closure attempts {r['closures']}")


if __name__ == "__main__":
    main()
