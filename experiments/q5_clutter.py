"""Q5: forbidden regions.

The task of the 120-target benchmark (one field vector at A, wire leaving the
loop at the junction, common requirements, 20 s) with forbidden balls added:
the wire and its radial lead must stay at least D = 0.10 from every ball.

Environments: for each target and level, n balls (level 1: 4, level 2: 8,
level 3: 16, level 4: 32) with radius 0.3 to 0.6 and centre 0.5 to 2.3 from A in a random
direction, none within 0.2 of the first 0.4 of the tangent line at the
junction.  One layout per (level, target), from a fixed seed.

Methods, each with obstacle handling during the search and the same final check:
  chained        planner with steering edges; tree edges entering a ball (with
                 the growth margin) are rejected; finished designs are checked
  gradient       penalty on penetration in the objective; finished designs are
                 checked; restarts as before
Ablations: each method with the final check only ("-check").

Usage: python3 experiments/q5_clutter.py [processes] [variant ...]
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

RES = os.path.join(os.path.dirname(__file__), "results")
D = 0.10
LEVELS = {1: 4, 2: 8, 3: 16, 4: 32}
_ORIG_OBJECTIVE = n3.objective


def make_env(level, idx):
    rng = np.random.default_rng(100000 * level + idx)
    start = n3.R0[None, :] + np.linspace(0.0, 0.4, 9)[:, None] * n3.T0[None, :]
    balls = []
    while len(balls) < LEVELS[level]:
        d = rng.normal(size=3)
        c = d / np.linalg.norm(d) * rng.uniform(0.5, 2.3)
        r = rng.uniform(0.3, 0.6)
        if np.linalg.norm(start - c, axis=1).min() < r + 0.2:
            continue
        balls.append((c, r))
    return balls


def ball_gap(pts, balls):
    """Smallest distance from points to any ball's surface (negative inside)."""
    return min(float((np.linalg.norm(pts - c, axis=1) - r).min()) for c, r in balls)


def lead_points(end, lead_to=6.0):
    Re = np.linalg.norm(end)
    return np.linspace(Re, max(lead_to, Re + 1.0), 300)[:, None] * (end / Re)[None, :]


def balls_ok(pts, balls):
    """Wire and radial lead at least D from every ball.  Returns (ok, reason)."""
    if ball_gap(pts, balls) < D:
        return False, "wire-ball"
    if ball_gap(lead_points(pts[-1]), balls) < D:
        return False, "lead-ball"
    return True, ""


def chained_one(args):
    variant, level, idx, target, budget = args
    target = np.asarray(target, float)
    balls = make_env(level, idx)
    reasons = {}

    def accept(pieces):
        pts = cn.chain_points(pieces, per_interval=60)
        ok, why = fair_check(pts)
        if ok:
            ok, why = balls_ok(pts, balls)
        reasons[why or "ok"] = reasons.get(why or "ok", 0) + 1
        return ok

    obstacles = (p4.LOOP,)
    if variant == "chained":
        obstacles += tuple((lambda x, c=c, r=r: np.linalg.norm(x - c, axis=1) - r) for c, r in balls)
    par = cn.ChainParams(accept=accept, clearance=cn.ChainClearance(D=D, skip=0.30, obstacles=obstacles), steer=True)
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=budget, par=par)
    rec = dict(variant=variant, level=level, idx=idx, target=target.tolist(), solved=pieces is not None, seconds=float(st["seconds"]),
               reasons=reasons, finished_by=st.get("finished_by"), balls=[[*np.round(c, 4).tolist(), round(r, 4)] for c, r in balls])
    if pieces is not None:
        v = p1.verify(pieces, target)
        pts = cn.chain_points(pieces, per_interval=60)
        rec.update(length=v["length"], error_2n=v["error_2n"], error_extrap=v["error_extrap"], max_curvature=v["max_curvature"],
                   ball_gap=min(ball_gap(pts, balls), ball_gap(lead_points(pts[-1]), balls)), n_pieces=len(pieces),
                   points=np.round(pts[:: max(1, len(pts) // 150)], 4).tolist())
    return rec


def gradient_one(args):
    variant, level, idx, target, budget = args
    target = np.asarray(target, float)
    balls = make_env(level, idx)
    reasons = {}
    C = np.array([c for c, _ in balls])
    Rb = np.array([r for _, r in balls])

    def objective(x, tgt, n_samp=120, **kw):
        base = _ORIG_OBJECTIVE(x, tgt, n_samp=n_samp, **kw)
        pts = n3.spline_points(x[1:], abs(x[0]) + 0.05, n_samp)
        pen = np.maximum(0.0, (Rb + 1.5 * D)[None, :] - np.linalg.norm(pts[:, None, :] - C[None, :, :], axis=2))
        return base + 10.0 * float(np.sum(pen ** 2)) / n_samp * 10.0

    def limits(pts, **_):
        ok, why = fair_check(pts)
        if ok:
            ok, why = balls_ok(pts, balls)
        reasons[why or "ok"] = reasons.get(why or "ok", 0) + 1
        return ok

    n3.objective = objective if variant == "gradient" else _ORIG_OBJECTIVE
    n3.polish, n3.limits_ok = p3._orig_polish, limits
    r = n3.run_B((idx, list(target), budget, True))
    n3.objective = _ORIG_OBJECTIVE
    rec = dict(variant=variant, level=level, idx=idx, target=target.tolist(), solved=r["solved"], seconds=r["seconds"],
               reasons=reasons, starts=r.get("starts"), balls=[[*np.round(c, 4).tolist(), round(rr, 4)] for c, rr in balls])
    if r["solved"]:
        pts = np.array(r["points"])
        m = p3.metrics(pts, target)
        rec.update(length=m["length"], max_curvature=m["max_curvature"], error_2n=m["polyline_field_error"],
                   ball_gap=min(ball_gap(pts, balls), ball_gap(lead_points(pts[-1]), balls)),
                   points=np.round(pts[:: max(1, len(pts) // 150)], 4).tolist())
    return rec


RUN = {"chained": chained_one, "chained-check": chained_one, "gradient": gradient_one, "gradient-check": gradient_one}


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    names = sys.argv[2:] or list(RUN)
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    recs2 = n2["records"][::3]
    limit = int(os.environ.get("Q5_LIMIT", len(recs2)))
    path = os.path.join(RES, "q5_clutter.json")
    out = json.load(open(path)) if os.path.exists(path) and limit >= len(recs2) else {}
    from multiprocessing import Pool
    for name in names:
        jobs = [(name, lv, r["idx"], r["target"], n2["budget"]) for lv in LEVELS for r in recs2[:limit]]
        with Pool(procs) as pool:
            recs = pool.map(RUN[name], jobs, chunksize=1)
        out[name] = recs
        if limit >= len(recs2):
            json.dump(out, open(path, "w"))
        line = f"{name}:"
        for lv in LEVELS:
            g = [r for r in recs if r["level"] == lv]
            s = [r for r in g if r["solved"]]
            line += (f" level {lv} ({LEVELS[lv]} balls) {len(s)}/{len(g)}" + (f", time {np.median([r['seconds'] for r in s]):.2f} s, "
                     f"length {np.median([r['length'] for r in s]):.2f}, min gap {min(r['ball_gap'] for r in s):.3f}, "
                     f"worst error {max(r['error_2n'] for r in s):.1e};" if s else ";"))
        print(line, flush=True)
    return out


if __name__ == "__main__":
    main()
