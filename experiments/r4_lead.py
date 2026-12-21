"""R4: the lead inside the plan.

A wire whose last tangent is radial and outward continues into the radial
lead with no bend, and the lead then adds no field at A.  So the terminal set
used here is {end tangent = end position / |end position|}:
  radial    the wire may end anywhere, with a radial outward tangent
  terminal  the wire must end at a prescribed point with that tangent
            (a point at distance 2.6 from A in a direction drawn per target)

Chained planner: the finishing piece is a steering solve with those end
conditions (coilflat.chain, ChainParams.finish).  In the tau gauge a radial
outward tangent is P' = 0 with tau falling: two linear conditions.
Gradient method: the same conditions as hard constraints on the spline's last
two control points while it optimises, and as exact conditions in the final
solve.  Both: 20 s to plan; common requirements on every candidate; then the
certified checks with the lead, and direct Biot-Savart on loop + wire + lead.

Usage: python3 experiments/r4_lead.py [processes] [chained|gradient|all] [radial|terminal|all] [limit]
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import chain as cn  # noqa: E402
from coilflat.fair import fair_check  # noqa: E402
import n3_baselines as n3  # noqa: E402
import p1_chain as p1  # noqa: E402
import p3_fair as p3  # noqa: E402
import p4_clearance as p4  # noqa: E402
import q3_length as q3  # noqa: E402
import q4_certify as q4  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
TERMINAL_RADIUS = 2.6


def terminal_of(idx):
    u = np.random.default_rng(31000 + idx).normal(size=3)
    u /= np.linalg.norm(u)
    return TERMINAL_RADIUS * u, u


def end_report(x, t, kind, idx):
    e = x / np.linalg.norm(x)
    rep = dict(end=np.round(x, 5).tolist(), radial_angle_deg=float(np.degrees(np.arccos(np.clip(t @ e, -1, 1)))))
    if kind == "terminal":
        rep["terminal_gap"] = float(np.linalg.norm(x - terminal_of(idx)[0]))
    return rep


def finish_record(rec, spans, x, t, points_fn, target, kind, idx):
    rec.update(end_report(x, t, kind, idx))
    c = q4.certify_design(spans, x, t, lead="bend")
    e2, ex = q4.total_field_error(points_fn, x, t, target)
    ok_end = rec["radial_angle_deg"] < 1e-3 and rec.get("terminal_gap", 0.0) < 1e-7
    rec.update(cert_limits=c["limits"], cert_clearance=c["clearance"], kappa_bound=c["kappa_bound"], error_2n=e2, error_extrap=ex,
               certified=bool(c["certified"] and ex < 1e-6 and ok_end))


def chained_one(args):
    idx, target, budget, kind = args
    target = np.asarray(target, float)

    def accept(pieces):
        return fair_check(cn.chain_points(pieces, per_interval=60))[0]

    shoot = None
    if kind == "terminal":
        import p6_closed as p6
        import m6_gluing as m6
        xT, tT = terminal_of(idx)
        tau0, P0, dP0 = m6.junction_state()
        xj, tj = cn.world_state(p1.ZCHART, tau0, np.asarray(P0, float), np.asarray(dP0, float), 1.0)
        task = dict(x0=xj, t0=tj, x_end=xT, t_end=tT, target=target)

        def shoot(spec, accs):
            if not len(accs):
                return None
            return p6.shoot_multi(spec, accs, task, time_limit=3.0)

    par = cn.ChainParams(accept=accept, clearance=p4.make_clearance(), steer=True, steer_mode="reweighted", shoot_fallback=False,
                         finish=kind, terminal=terminal_of(idx) if kind == "terminal" else None, terminal_shoot=shoot, max_pieces=6)
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=budget, par=par)
    rec = dict(method="chained", kind=kind, idx=idx, target=target.tolist(), solved=pieces is not None, seconds=float(st["seconds"]),
               finished_by=st.get("finished_by"), nodes=st["nodes"], steer_tried=int(st.get("steer_tried", 0)))
    if pieces is None:
        return rec
    x, t = q4.chain_end(pieces)
    rec.update(length=cn.chain_length(pieces, q4.K), n_pieces=len(pieces), geometry=p1.geometry(pieces))
    finish_record(rec, q4.chain_spans(pieces), x, t, lambda m: cn.chain_points(pieces, per_interval=m), target, kind, idx)
    return rec


def _slerp(a, b, s):
    om = np.arccos(np.clip(a @ b, -1, 1))
    if om < 1e-6:
        return a
    return (np.sin((1 - s) * om) * a + np.sin(s * om) * b) / np.sin(om)


def route_one(args):
    """Chained wire to a prescribed terminal by steering alone: waypoint states
    from the junction toward the terminal (directions through a random
    intermediate direction, at most about 30 degrees apart, radius bulging
    outward), one steer.connect_world per segment.  Each segment is asked for
    the field of the plain arc between its waypoints plus a share of the rest
    of the target; the last ends at the terminal and takes the remainder."""
    import coilflat as cf
    from coilflat import steer
    import m6_gluing as m6
    idx, target, budget, kind = args
    target = np.asarray(target, float)
    xT, tT = terminal_of(idx)
    rng = np.random.default_rng(41000 + idx)
    x0, t0 = np.array(n3.R0, float), np.array(n3.T0, float)
    e0, eT = x0 / np.linalg.norm(x0), xT / np.linalg.norm(xT)
    lim = q4.LIM
    t_start = time.perf_counter()
    rec = dict(method="chained", kind=kind, idx=idx, target=target.tolist(), solved=False, attempts=0, segments_failed=0)
    def guide(x0, t0, f_done):
        """A smooth guide in world space from (x0, t0) to the terminal: two cubic Hermite spans
        through a random middle state, cut into segments of at most about 26 degrees of sweep
        and 40 degrees of turn.  f_done is the field already supplied before the guide starts."""
        e0 = x0 / np.linalg.norm(x0)
        mid = _slerp(e0, eT, 0.5) + 0.4 * rng.normal(size=3) + 0.5 * rng.random() * t0
        mid /= np.linalg.norm(mid)
        M = (0.5 * (np.linalg.norm(x0) + TERMINAL_RADIUS) + rng.uniform(-0.2, 0.6)) * mid
        tM = (xT - x0) + 0.5 * rng.normal(size=3) * np.linalg.norm(xT - x0)
        tM /= np.linalg.norm(tM)
        X, T, nat = [x0], [t0], []
        for (a, ta), (b, tb) in (((x0, t0), (M, tM)), ((M, tM), (xT, tT))):
            L = np.linalg.norm(b - a) * rng.uniform(0.8, 1.6)
            u = np.linspace(0, 1, 241)[:, None]
            pts = (2 * u ** 3 - 3 * u ** 2 + 1) * a + (u ** 3 - 2 * u ** 2 + u) * L * ta + (-2 * u ** 3 + 3 * u ** 2) * b + (u ** 3 - u ** 2) * L * tb
            d = np.diff(pts, axis=0)
            d = np.vstack([d[:1], d]) / np.linalg.norm(np.vstack([d[:1], d]), axis=1)[:, None]
            d[0], d[-1] = ta, tb
            dirs = pts / np.linalg.norm(pts, axis=1)[:, None]
            sweep = np.concatenate([[0.0], np.cumsum(np.arccos(np.clip(np.sum(dirs[1:] * dirs[:-1], axis=1), -1, 1)))])
            turn = np.concatenate([[0.0], np.cumsum(np.arccos(np.clip(np.sum(d[1:] * d[:-1], axis=1), -1, 1)))])
            n_j = int(max(1, np.ceil(sweep[-1] / np.deg2rad(26)), np.ceil(turn[-1] / np.deg2rad(40))))
            cuts = [int(round(k * 240 / n_j)) for k in range(n_j + 1)]
            for k0, k1 in zip(cuts[:-1], cuts[1:]):
                seg = pts[k0:k1 + 1]
                nat.append(cf.segment_field(seg[:-1], seg[1:], K=q4.K).sum(axis=0))
                X.append(pts[k1]); T.append(d[k1])
        if min(np.linalg.norm(p) for p in X) < 0.7:
            return None
        cap = np.array([np.linalg.norm(v) for v in nat]) + 1e-3
        rest = target - f_done - np.sum(nat, axis=0)
        return float(np.linalg.norm(rest) / cap.sum()), X, T, nat, rest, cap

    # First piece: a free-end steering connection from the junction that supplies whatever the guide's own
    # field leaves over (drawn guides rarely have the target's field; asking their segments for the
    # difference needs more field than their length gives).  Then guides from its end to the terminal.
    tau0, P0, dP0 = m6.junction_state()
    P0, dP0 = np.asarray(P0, float), np.asarray(dP0, float)
    zc = p1.ZCHART
    queue = []
    while time.perf_counter() - t_start < budget:
        if not queue:
            g0 = guide(x0, t0, np.zeros(3))
            if g0 is None:
                continue
            f1 = target - rng.uniform(0.6, 1.2) * np.sum(g0[3], axis=0)
            s = rng.choice([0.2, 0.3, 0.45, 0.65, 0.9])
            b1, _ = steer.connect_best(np.linspace(tau0, tau0 * (1 + s), 6), P0, dP0, zc.field_to_chart(f1), lim, K=q4.K, rho_max=2.5)
            rec["first_pieces_tried"] = rec.get("first_pieces_tried", 0) + 1
            if b1 is None:
                continue
            x1, t1 = cn.world_state(zc, b1.taus[-1], b1.P[-1], b1.dP[-1], 1.0)
            cand = [g for g in (guide(x1, t1, f1) for _ in range(60)) if g is not None and g[0] < 0.25]
            rec["guides_drawn"] = rec.get("guides_drawn", 0) + 60
            queue = [(g, b1, f1) for g in sorted(cand, key=lambda g: g[0])[:6]]
            if not queue:
                continue
        (_, X, T, nat, rest, cap), b1, f1 = queue.pop(0)
        rec["attempts"] += 1
        n_seg = len(nat)
        shares = cap / cap.sum()
        pieces, done, ok = [(zc, b1)], f1.copy(), True
        for j in range(n_seg):
            f = nat[j] + shares[j] * rest if j < n_seg - 1 else target - done
            ch, br, info = steer.connect_world(X[j], T[j], X[j + 1], T[j + 1], f, lim, rng, K=q4.K, n_charts=8)
            if br is None:
                ok = False
                rec["segments_failed"] += 1
                break
            pieces.append((ch, br))
            done = done + f
        if not ok or not fair_check(cn.chain_points(pieces, per_interval=60))[0]:
            continue
        rec.update(solved=True, seconds=time.perf_counter() - t_start, length=cn.chain_length(pieces, q4.K), n_pieces=len(pieces),
                   geometry=p1.geometry(pieces), finished_by="route")
        x, t = q4.chain_end(pieces)
        finish_record(rec, q4.chain_spans(pieces), x, t, lambda m: cn.chain_points(pieces, per_interval=m), target, kind, idx)
        return rec
    rec["seconds"] = time.perf_counter() - t_start
    return rec


# ------------------------------------------------------------ gradient

def _project(free, xT):
    F = np.array(free, float).reshape(-1, 3).copy()
    if xT is not None:
        F[-1] = xT
    R = np.linalg.norm(F[-1])
    e = F[-1] / R
    F[-2] = e * np.clip(F[-2] @ e, 0.3 * R, 0.97 * R)        # last two control points on one ray from A: radial end tangent
    return F.ravel()


def _spline_ctrl(x):
    return x[1:].reshape(-1, 3)


def gradient_one(args):
    idx, target, budget, kind = args
    target = np.asarray(target, float)
    xT = terminal_of(idx)[0] if kind == "terminal" else None
    orig_sp, orig_pol, orig_lim = n3.spline_points, n3.polish, n3.limits_ok
    n3.spline_points = lambda free, lam, n: orig_sp(_project(free, xT), lam, n)

    def terminal(x):
        F = _spline_ctrl(x)
        t = F[-1] - F[-2]
        e = F[-1] / np.linalg.norm(F[-1])
        r = np.cross(t / np.linalg.norm(t), e)
        return np.concatenate([r, F[-1] - xT]) if xT is not None else r

    accept = lambda pts: fair_check(pts)[0]                                  # noqa: E731
    n3.polish, n3.limits_ok = p3._orig_polish, lambda pts, **_: fair_check(pts)[0]
    t0 = time.perf_counter()
    try:
        r = n3.run_B((idx, list(target), budget, True))
    finally:
        n3.spline_points, n3.polish, n3.limits_ok = orig_sp, orig_pol, orig_lim
    rec = dict(method="gradient", kind=kind, idx=idx, target=target.tolist(), solved=False, seconds=float(r["seconds"]),
               optimiser_found=bool(r["solved"]), starts=r["starts"])
    if not r["solved"]:
        return rec
    q3.TERMINAL = terminal
    try:
        x = q3.shorten_spline(np.array(r["points"]), target, accept, rounds=0, time_limit=20.0)
    finally:
        q3.TERMINAL = None
    rec["seconds_total"] = time.perf_counter() - t0
    if x is None:
        return rec
    F = _spline_ctrl(x)
    e, t = F[-1].copy(), (F[-1] - F[-2]) / np.linalg.norm(F[-1] - F[-2])
    if t @ e <= 0:
        return rec
    rec.update(solved=True, length=float(q3.geometry(q3.curve(x, 1600))[0]), points=np.round(q3.curve(x, 150), 4).tolist())
    finish_record(rec, q4.spline_spans(x), e, t, lambda m: q3.curve(x, 4 * m), target, kind, idx)
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    methods = ["chained", "gradient"] if len(sys.argv) < 3 or sys.argv[2] == "all" else [sys.argv[2]]      # also: chained-route (terminal only)
    kinds = ["radial", "terminal"] if len(sys.argv) < 4 or sys.argv[3] == "all" else [sys.argv[3]]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 6
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    path = os.path.join(RES, "r4_lead.json")
    out = json.load(open(path)) if os.path.exists(path) and limit > 1000 else {}
    from multiprocessing import Pool
    for kind in kinds:
        for m in methods:
            jobs = [(r["idx"], r["target"], n2["budget"], kind) for r in n2["records"][:limit]]
            t0 = time.perf_counter()
            with Pool(procs) as pool:
                fn = gradient_one if m == "gradient" else (route_one if m == "chained-route" else chained_one)
                recs = pool.map(fn, jobs, chunksize=1)
            out[f"{m} {kind}"] = recs
            if limit > 1000:
                json.dump(out, open(path, "w"))
            s = [r for r in recs if r["solved"]]
            c = [r for r in s if r["certified"]]
            print(f"{m} {kind}: solved {len(s)}/{len(recs)}, certified {len(c)}; "
                  + (f"time median {np.median([r['seconds'] for r in s]):.2f} s; length median {np.median([r['length'] for r in s]):.2f}; "
                     f"worst whole-wire field error {max(r['error_extrap'] for r in s):.1e}; worst radial angle "
                     f"{max(r['radial_angle_deg'] for r in s):.1e} deg; " if s else "")
                  + f"wall {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
