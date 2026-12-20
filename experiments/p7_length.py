"""P7: shortening finished chained designs.

The shortening step is coilflat.multishoot.shorten: the multiple-shooting
problem of P6 with a length term, alternated with an exact restore of field,
junctions, ends and limits.

Parts
  closed  the 40 closed-coil tasks of P6: search, close, shorten.
  open    the 120 targets under the common requirements (P4 configuration):
          plan, then shorten, accepting a round only if the common
          requirements (fair_check: limits, clearance to loop, wire and lead)
          still hold.
  arcs    the circular-arc problems of N6 (known good design: continue the
          loop), planned by the chained planner and shortened.

Usage: python3 experiments/p7_length.py [processes] [closed|open|arcs|all] [limit]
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
from coilflat import multishoot as ms  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.fair import fair_check  # noqa: E402
import m6_gluing as m6  # noqa: E402
import p1_chain as p1  # noqa: E402
import p3_fair as p3  # noqa: E402
import p4_clearance as p4  # noqa: E402
import p6_closed as p6  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
K = 1.0
SHORTEN_SECONDS = float(os.environ.get("P7_SHORTEN_SECONDS", 40.0))


def geom(pieces, per=8):
    return [dict(axis=c.axis.tolist(), points=np.round(c.to_world(b.wire(b.sample_taus(per), order=0)[:, :, 0]), 4).tolist())
            for c, b in pieces]


def closed_one(args):
    idx, budget = args
    rng = np.random.default_rng(9000 + idx)
    task = p6.make_task(rng)
    t0 = time.perf_counter()
    pieces = None
    while time.perf_counter() - t0 < budget and pieces is None:
        out = p6.build_chain(task, rng, time_limit=min(10.0, budget - (time.perf_counter() - t0)))
        if out is not None:
            pieces = p6.shoot_multi(out[0], out[1], task, time_limit=p6.CLOSE_SECONDS)
    rec = dict(idx=idx, solved=pieces is not None, seconds_plan=time.perf_counter() - t0, target=task["target"].tolist(),
               radius=task["radius"], circle_length=2 * np.pi * task["radius"], start=[task["x0"].tolist(), task["t0"].tolist()])
    if pieces is None:
        return rec
    v0 = p6.verify(pieces, task)
    info = {}
    t1 = time.perf_counter()
    sp = ms.shorten(pieces, task["target"], p6.LIM, K=K, close_to=(task["x0"], task["t0"]), length_weight=1.0,
                    time_limit=SHORTEN_SECONDS, info=info)
    rec.update(seconds_shorten=time.perf_counter() - t1, before={k: v0[k] for k in ("length", "max_curvature", "R_min", "R_max", "error_extrap")},
               geometry_before=geom(pieces), shortened=sp is not None, rounds_kept=info.get("kept"), rounds_rejected=info.get("rejected"),
               n_pieces=len(pieces), length_bound=float(p6.LIM.R_min ** 2 * np.linalg.norm(task["target"]) / K))
    if sp is not None:
        v = p6.verify(sp, task)
        rec.update(after={k: v[k] for k in ("length", "max_curvature", "R_min", "R_max", "error_extrap", "error_2n", "closure_gap",
                                            "closure_angle", "min_self_distance")},
                   worst_junction_gap=max(v["junction_gaps"]), geometry=geom(sp))
    return rec


def open_one(args):
    idx, target, budget = args
    target = np.asarray(target, float)

    def accept(pieces):
        return fair_check(cn.chain_points(pieces, per_interval=60))[0]

    par = cn.ChainParams(accept=accept, clearance=p4.make_clearance())
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=budget, par=par)
    rec = dict(idx=idx, target=target.tolist(), solved=pieces is not None, seconds_plan=float(st["seconds"]),
               length_bound=float(0.25 * np.linalg.norm(target) / K))
    if pieces is None:
        return rec
    v0 = p1.verify(pieces, target)
    info = {}
    t1 = time.perf_counter()
    sp = ms.shorten(pieces, target, pl.Limits(), K=K, accept=accept, length_weight=1.0, time_limit=SHORTEN_SECONDS, info=info)
    rec.update(seconds_shorten=time.perf_counter() - t1, n_pieces=len(pieces), misfit=info.get("misfit"), why=info.get("why"),
               before=dict(length=v0["length"], max_curvature=v0["max_curvature"], error_extrap=v0["error_extrap"]),
               geometry_before=geom(pieces, 12), shortened=sp is not None, rounds_kept=info.get("kept"),
               rounds_rejected=info.get("rejected"))
    if sp is not None:
        v = p1.verify(sp, target)
        pts = cn.chain_points(sp, per_interval=60)
        rec.update(after=dict(length=v["length"], max_curvature=v["max_curvature"], R_min=v["R_min"], R_max=v["R_max"],
                              error_extrap=v["error_extrap"], error_2n=v["error_2n"], fair=bool(fair_check(pts)[0]),
                              worst_junction_gap=max(v["junction_gaps"]) if v.get("junction_gaps") else 0.0),
                   geometry=geom(sp, 12))
    return rec


def arc_one(args):
    ang, floor, seed, budget = args
    target = np.array([0.0, -K * ang / m6.A_RADIUS, 0.0])
    lim = pl.Limits(R_min=floor, R_max=8.0, kappa_max=10.0)
    pieces, st = p1.solve(target, seed=7000 + seed, total_time=budget, par=cn.ChainParams(), lim=lim)
    rec = dict(angle=ang, floor=floor, seed=seed, solved=pieces is not None, arc_length=m6.A_RADIUS * ang,
               length_bound=float(floor ** 2 * np.linalg.norm(target) / K), seconds_plan=float(st["seconds"]))
    if pieces is None:
        return rec
    v0 = p1.verify(pieces, target)
    info = {}
    soft = ms.soft_limits(lim, R_min=1.02 if floor > 1 else 1.2)
    sp = ms.shorten(pieces, target, lim, K=K, soft=soft, length_weight=1.0, time_limit=SHORTEN_SECONDS, info=info)
    rec.update(n_pieces=len(pieces), before=dict(length=v0["length"], max_curvature=v0["max_curvature"]), shortened=sp is not None,
               rounds_kept=info.get("kept"), why=info.get("why"), geometry_before=geom(pieces, 12))
    if sp is not None:
        v = p1.verify(sp, target)
        rec.update(after=dict(length=v["length"], max_curvature=v["max_curvature"], R_min=v["R_min"], R_max=v["R_max"],
                              error_extrap=v["error_extrap"], error_2n=v["error_2n"]), geometry=geom(sp, 12))
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
    from multiprocessing import Pool
    path = os.path.join(RES, "p7_length.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    out["shorten_seconds"] = SHORTEN_SECONDS
    with Pool(procs) as pool:
        if part in ("closed", "all"):
            out["closed"] = pool.map(closed_one, [(i, 30.0) for i in range(min(40, limit))], chunksize=1)
            s = [r for r in out["closed"] if r.get("shortened")]
            print(f"closed: {sum(r['solved'] for r in out['closed'])} planned, {len(s)} shortened; length/circle median "
                  f"{np.median([r['before']['length'] / r['circle_length'] for r in s]):.2f} -> {np.median([r['after']['length'] / r['circle_length'] for r in s]):.2f}")
        if part in ("open", "all"):
            n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
            out["open"] = pool.map(open_one, [(r["idx"], r["target"], n2["budget"]) for r in n2["records"][:limit]], chunksize=1)
            s = [r for r in out["open"] if r.get("shortened")]
            print(f"open: {sum(r['solved'] for r in out['open'])} planned, {len(s)} shortened; length median "
                  f"{np.median([r['before']['length'] for r in s]):.2f} -> {np.median([r['after']['length'] for r in s]):.2f}")
        if part in ("arcs", "all"):
            jobs = [(a, f, s, 20.0) for a in (0.2, 0.4) for f in (1.6, 0.5) for s in range(4)][:limit]
            out["arcs"] = pool.map(arc_one, jobs, chunksize=1)
            for r in out["arcs"]:
                print(f"arc {r['angle']} floor {r['floor']} seed {r['seed']}: " + (
                    f"{r['before']['length']:.3f} -> {r['after']['length']:.3f} (arc {r['arc_length']:.3f})" if r.get("shortened")
                    else ("planned, not shortened" if r["solved"] else "not solved")))
    json.dump(out, open(path, "w"))


if __name__ == "__main__":
    main()
