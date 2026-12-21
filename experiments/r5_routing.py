"""R5: routing benchmarks (environments in coilflat.routing, defined before any run).

Each task: one of 20 targets (every sixth of the 120), one environment level
(1 to 4), one kind of end ("exit": end anywhere outside the shell with a
radial tangent; "terminal": end at a fixed point beyond a designated hole).
Requirements: the common ones, clearance D from the shell and wall for wire
and lead, and the end condition.

Methods, 30 s per task, neither told where the holes are except through the
obstacle functions (and the terminal, where there is one):
  chained   tree with obstacle rejection of edges, finishing by steering
            (exit: radial end, tried from nodes whose outward ray is free;
            terminal: tree aimed at the terminal, steering or multiple
            shooting onto it)
  gradient  L-BFGS restarts with a penalty on penetration depth (signed
            distance, so the penalty has a gradient inside an obstacle), the
            end condition as a hard constraint on the last control points,
            then the exact solve; up to 20 s more for that last step
Finished designs: certified limits, certified clearance (self, loop, lead),
certified obstacle clearance, direct Biot-Savart on loop + wire + lead.

Usage: python3 experiments/r5_routing.py [processes] [chained|gradient|all] [limit per level]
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
from coilflat import certify as ce  # noqa: E402
from coilflat import chain as cn  # noqa: E402
from coilflat import routing as rt  # noqa: E402
from coilflat.fair import fair_check  # noqa: E402
import m6_gluing as m6  # noqa: E402
import n3_baselines as n3  # noqa: E402
import p1_chain as p1  # noqa: E402
import p3_fair as p3  # noqa: E402
import p4_clearance as p4  # noqa: E402
import p6_closed as p6  # noqa: E402
import q3_length as q3  # noqa: E402
import q4_certify as q4  # noqa: E402
import r4_lead as r4  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
D = 0.10
BUDGET = 30.0
KINDS = ("exit", "terminal")
_ORIG_OBJECTIVE = n3.objective


def env_record(task):
    return dict(axes=np.round(task["axes"], 5).tolist(), alpha=task["alpha"], hole=task["hole"],
                balls=None if task["balls"] is None else np.round(task["balls"], 4).tolist(),
                terminal=np.round(task["terminal"][0], 5).tolist())


def certify(rec, spans, x, t, points_fn, target, task, kind):
    e = x / np.linalg.norm(x)
    rec["radial_angle_deg"] = float(np.degrees(np.arccos(np.clip(t @ e, -1, 1))))
    c = q4.certify_design(spans, x, t, lead="bend")
    tail, step = ce.radial_lead(x)
    o = ce.certify_obstacles(spans, rt.obstacle_distance(task), D=D, tail=tail, tail_step=step)
    e2, ex = q4.total_field_error(points_fn, x, t, target)
    end_ok = rec["radial_angle_deg"] < 1e-3 and (np.linalg.norm(x) >= rt.R_END if kind == "exit"
                                                  else np.linalg.norm(x - task["terminal"][0]) < 1e-7)
    rec.update(cert_limits=c["limits"], cert_clearance=c["clearance"], cert_obstacles=o["status"], obstacle_margin=o["margin"],
               error_extrap=ex, end_ok=bool(end_ok), end=np.round(x, 5).tolist(),
               certified=bool(c["certified"] and o["status"] == "pass" and ex < 1e-6 and end_ok))


def chained_one(args):
    level, idx, target, kind = args
    target = np.asarray(target, float)
    task = rt.make_task(level, idx)
    dist = rt.obstacle_distance(task)
    reasons = {}

    def accept(pieces):
        pts = cn.chain_points(pieces, per_interval=60)
        ok, why = fair_check(pts)
        if ok:
            ok, why = rt.route_ok(pts, task, kind, D)
        reasons[why or "ok"] = reasons.get(why or "ok", 0) + 1
        return ok

    def gate(x):                                              # exit: the outward ray from the node is free
        r0 = np.linalg.norm(x)
        ray = np.linspace(r0, max(3.0, r0 + 0.5), 40)[:, None] * (x / r0)[None, :]
        return bool(dist(ray).min() >= 0.5 * D)

    shoot = None
    if kind == "terminal":
        tau0, P0, dP0 = m6.junction_state()
        xj, tj = cn.world_state(p1.ZCHART, tau0, np.asarray(P0, float), np.asarray(dP0, float), 1.0)
        ctask = dict(x0=xj, t0=tj, x_end=task["terminal"][0], t_end=task["terminal"][1], target=target)

        def shoot(spec, accs):
            return p6.shoot_multi(spec, accs, ctask, time_limit=3.0) if len(accs) else None

    par = cn.ChainParams(accept=accept, clearance=cn.ChainClearance(D=D, skip=0.30, obstacles=(p4.LOOP,) + tuple(task["obstacles"])),
                         steer=True, steer_mode="reweighted", shoot_fallback=False, max_pieces=6,
                         finish="radial" if kind == "exit" else "terminal", finish_gate=gate if kind == "exit" else None,
                         terminal=task["terminal"] if kind == "terminal" else None, terminal_shoot=shoot)
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=BUDGET, par=par)
    rec = dict(method="chained", level=level, kind=kind, idx=idx, target=target.tolist(), solved=pieces is not None,
               seconds=float(st["seconds"]), nodes=st["nodes"], trees=st["trees"], finished_by=st.get("finished_by"), reasons=reasons,
               env=env_record(task))
    if pieces is None:
        return rec
    x, t = q4.chain_end(pieces)
    rec.update(length=cn.chain_length(pieces, q4.K), n_pieces=len(pieces),
               points=np.round(cn.chain_points(pieces, per_interval=12), 4).tolist())
    certify(rec, q4.chain_spans(pieces), x, t, lambda m: cn.chain_points(pieces, per_interval=m), target, task, kind)
    return rec


def _run_from_starts(start_points, target, limits_ok):
    """The gradient method's own loop (n3.run_B) with given starting curves in place of random ones (R6)."""
    from scipy.optimize import minimize
    t0 = time.perf_counter()
    best, starts = None, 0
    for pts0 in start_points:
        left = BUDGET - (time.perf_counter() - t0)
        if left <= 0:
            break
        for n_ctrl in (8, 10):
            starts += 1
            x0 = q3.fit_spline(np.asarray(pts0, float), n_ctrl)
            res = minimize(n3.objective, x0, args=(target,), method="L-BFGS-B",
                           options=dict(maxiter=150, maxfun=int(min(6000, max(200, left * 400)))))
            pts = n3.spline_points(res.x[1:], abs(res.x[0]) + 0.05, 400)
            if np.linalg.norm(n3.poly_field(pts) - target) < 0.15:
                out = n3.polish(pts, target)
                if out is not None and limits_ok(out):
                    best = out
                    break
        if best is not None:
            break
    rec = dict(solved=best is not None, seconds=time.perf_counter() - t0, starts=starts)
    if best is not None:
        rec["points"] = best.tolist()
    return rec


def gradient_one(args, start_points=None):
    level, idx, target, kind = args
    target = np.asarray(target, float)
    task = rt.make_task(level, idx)
    sdist = rt.signed_distance(task)
    xT = task["terminal"][0] if kind == "terminal" else None
    reasons = {}
    orig_sp, orig_pol, orig_lim = n3.spline_points, n3.polish, n3.limits_ok
    n3.spline_points = lambda free, lam, n: orig_sp(r4._project(free, xT), lam, n)

    def objective(x, tgt, n_samp=120, **kw):
        base = _ORIG_OBJECTIVE(x, tgt, n_samp=n_samp, **kw)
        pts = n3.spline_points(x[1:], abs(x[0]) + 0.05, n_samp)
        pen = np.maximum(0.0, 1.5 * D - sdist(pts))
        val = base + 100.0 * float(np.sum(pen ** 2)) / n_samp
        Re = np.linalg.norm(pts[-1])
        lead = np.linspace(Re, Re + 1.5, 16)[:, None] * (pts[-1] / Re)[None, :]
        val += 100.0 * float(np.sum(np.maximum(0.0, 1.5 * D - sdist(lead)) ** 2)) / 16
        if kind == "exit":
            val += 10.0 * max(0.0, rt.R_END + 0.05 - Re) ** 2
        return val

    def loose(pts, **_):                                      # before the exact solve the end need not be exact
        ok, why = fair_check(pts)
        if ok:
            dist = rt.obstacle_distance(task)
            if dist(pts).min() < D or dist(rt.lead_points(pts[-1])).min() < D:
                ok, why = False, "obstacle"
            elif kind == "exit" and np.linalg.norm(pts[-1]) < rt.R_END:
                ok, why = False, "ends inside"
        reasons[why or "ok"] = reasons.get(why or "ok", 0) + 1
        return ok

    def strict(pts):
        ok, why = fair_check(pts)
        if ok:
            ok, why = rt.route_ok(pts, task, kind, D) if kind == "exit" else (rt.obstacle_distance(task)(pts).min() >= D
                                                                              and rt.obstacle_distance(task)(rt.lead_points(pts[-1])).min() >= D, "obstacle")
        return bool(ok)

    def terminal(x):
        F = x[1:].reshape(-1, 3)
        t = F[-1] - F[-2]
        e = F[-1] / np.linalg.norm(F[-1])
        r = np.cross(t / np.linalg.norm(t), e)
        return np.concatenate([r, F[-1] - xT]) if xT is not None else r

    n3.objective, n3.polish, n3.limits_ok = objective, p3._orig_polish, loose
    t0 = time.perf_counter()
    try:
        if start_points is None:
            r = n3.run_B((idx, list(target), BUDGET, True))
        else:
            r = _run_from_starts(start_points, target, loose)
    finally:
        n3.spline_points, n3.polish, n3.limits_ok, n3.objective = orig_sp, orig_pol, orig_lim, _ORIG_OBJECTIVE
    rec = dict(method="gradient", level=level, kind=kind, idx=idx, target=target.tolist(), solved=False, seconds=float(r["seconds"]),
               optimiser_found=bool(r["solved"]), starts=r["starts"], reasons=reasons, env=env_record(task))
    if not r["solved"]:
        return rec
    q3.TERMINAL = terminal
    try:
        x = q3.shorten_spline(np.array(r["points"]), target, strict, rounds=0, time_limit=20.0)
    finally:
        q3.TERMINAL = None
    rec["seconds_total"] = time.perf_counter() - t0
    if x is None:
        return rec
    F = x[1:].reshape(-1, 3)
    e, t = F[-1].copy(), (F[-1] - F[-2]) / np.linalg.norm(F[-1] - F[-2])
    if t @ e <= 0:
        return rec
    rec.update(solved=True, length=float(q3.geometry(q3.curve(x, 1600))[0]), points=np.round(q3.curve(x, 150), 4).tolist())
    certify(rec, q4.spline_spans(x), e, t, lambda m: q3.curve(x, 4 * m), target, task, kind)
    return rec


def summarise(out):
    lines = []
    for kind in KINDS:
        for level in rt.LEVELS:
            row = f"  {kind:8s} level {level}:"
            for m in ("chained", "gradient"):
                g = [r for r in out.get(m, []) if r["kind"] == kind and r["level"] == level]
                if not g:
                    continue
                c = [r for r in g if r.get("certified")]
                row += (f"  {m} {len(c)}/{len(g)} certified ({sum(r['solved'] for r in g)} found)"
                        + (f", {np.median([r['seconds'] for r in c]):.1f} s, length {np.median([r['length'] for r in c]):.2f}" if c else ""))
            lines.append(row)
    return "\n".join(lines)


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    methods = ["chained", "gradient"] if len(sys.argv) < 3 or sys.argv[2] == "all" else [sys.argv[2]]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    recs2 = n2["records"][::6][:limit]
    path = os.path.join(RES, "r5_routing.json")
    out = json.load(open(path)) if os.path.exists(path) and limit >= 20 else {}
    from multiprocessing import Pool
    for m in methods:
        jobs = [(lv, r["idx"], r["target"], kind) for kind in KINDS for lv in rt.LEVELS for r in recs2]
        t0 = time.perf_counter()
        with Pool(procs) as pool:
            out[m] = pool.map(chained_one if m == "chained" else gradient_one, jobs, chunksize=1)
        if limit >= 20:
            json.dump(out, open(path, "w"))
        print(f"{m}: wall {time.perf_counter() - t0:.0f} s", flush=True)
    print(summarise(out), flush=True)


if __name__ == "__main__":
    main()
