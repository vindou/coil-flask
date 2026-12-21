"""R6: steering as the gradient method's start.

A  Free space, kinked lead, the 120 targets (the setting of Q3).  The R3
   planner's design (most are a single steering solve) is handed to the
   gradient method's equal-effort shortener (q3.shorten_spline, 40 s) and to
   the planner's own shortener (multishoot.shorten, 40 s).  Compared with the
   gradient method shortened from its own start (Q3's stored results).
B  Radial end (R4), every second target.  The same, with the end condition
   kept: planner's radial design -> gradient shortener; gradient's own radial
   design -> gradient shortener; planner's own shortener.
C  Routing (R5), all 160 tasks.  The gradient method's loop started from
   steering designs (free-space radial finishes from several seeds, which know
   nothing of the obstacles) in place of its random starts, same 30 s.

Usage: python3 experiments/r6_init.py A|B|C [processes]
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
from coilflat import routing as rt  # noqa: E402
from coilflat.fair import fair_check  # noqa: E402
import n3_baselines as n3  # noqa: E402
import p1_chain as p1  # noqa: E402
import p3_fair as p3  # noqa: E402
import p4_clearance as p4  # noqa: E402
import q3_length as q3  # noqa: E402
import q4_certify as q4  # noqa: E402
import r4_lead as r4  # noqa: E402
import r5_routing as r5  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
SHORTEN = 40.0
K = 1.0


def _accept_pieces(pieces):
    return fair_check(cn.chain_points(pieces, per_interval=60))[0]


def _accept_points(pts):
    return fair_check(pts)[0]


def _spline_report(x, target, lead):
    F = x[1:].reshape(-1, 3)
    e, t = q4.spline_end(x) if lead == "kink" else (F[-1].copy(), (F[-1] - F[-2]) / np.linalg.norm(F[-1] - F[-2]))
    c = q4.certify_design(q4.spline_spans(x), e, t, lead=lead)
    v = q3.verify_spline(x, target)
    return dict(length=float(q3.geometry(q3.curve(x, 1600))[0]), certified=bool(c["certified"]), error=v.get("error_extrap", v.get("error")),
                points=np.round(q3.curve(x, 120), 4).tolist())


def _chain_report(pieces, target, lead):
    x, t = q4.chain_end(pieces)
    c = q4.certify_design(q4.chain_spans(pieces), x, t, lead=lead)
    return dict(length=cn.chain_length(pieces, K), certified=bool(c["certified"]), error=p1.verify(pieces, target)["error_extrap"])


def part_a(args):
    idx, target = args
    target = np.asarray(target, float)
    par = cn.ChainParams(accept=_accept_pieces, clearance=p4.make_clearance(), steer=True, steer_mode="reweighted")
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=20.0, par=par)
    rec = dict(idx=idx, target=target.tolist(), planned=pieces is not None)
    if pieces is None:
        return rec
    rec.update(single_solve=st.get("finished_by") == "steer-root", plan=_chain_report(pieces, target, "kink"))
    sp = ms.shorten(pieces, target, pl.Limits(), K=K, accept=_accept_pieces, length_weight=1.0, time_limit=SHORTEN)
    if sp is not None:
        rec["planner_shortened"] = _chain_report(sp, target, "kink")
    info = {}
    x = q3.shorten_spline(cn.chain_points(pieces, per_interval=60), target, _accept_points, time_limit=SHORTEN, info=info)
    rec["gradient_why"] = info.get("why")
    if x is not None:
        rec["gradient_from_planner"] = _spline_report(x, target, "kink")
        rec["gradient_from_planner"]["length_start"] = info.get("length_start")
    return rec


def _radial_terminal(x):
    F = x[1:].reshape(-1, 3)
    t = F[-1] - F[-2]
    return np.cross(t / np.linalg.norm(t), F[-1] / np.linalg.norm(F[-1]))


def _shorten_radial(points, target):
    q3.TERMINAL = _radial_terminal
    try:
        info = {}
        x = q3.shorten_spline(np.asarray(points, float), target, _accept_points, time_limit=SHORTEN, info=info)
    finally:
        q3.TERMINAL = None
    if x is None:
        return None
    F = x[1:].reshape(-1, 3)
    if (F[-1] - F[-2]) @ F[-1] <= 0:
        return None
    out = _spline_report(x, target, "bend")
    out["length_start"] = info.get("length_start")
    return out


def part_b(args):
    idx, target = args
    target = np.asarray(target, float)
    rec = dict(idx=idx, target=target.tolist())
    par = cn.ChainParams(accept=_accept_pieces, clearance=p4.make_clearance(), steer=True, steer_mode="reweighted", shoot_fallback=False,
                         finish="radial")
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=20.0, par=par)
    rec["planned"] = pieces is not None
    if pieces is not None:
        rec["plan"] = _chain_report(pieces, target, "bend")
        sp = ms.shorten(pieces, target, pl.Limits(), K=K, accept=_accept_pieces, length_weight=1.0, time_limit=SHORTEN)
        if sp is not None:
            rec["planner_shortened"] = _chain_report(sp, target, "bend")
        g = _shorten_radial(cn.chain_points(pieces, per_interval=60), target)
        if g is not None:
            rec["gradient_from_planner"] = g
    own = r4.gradient_one((idx, list(target), 20.0, "radial"))
    if own["solved"]:
        rec["gradient_own"] = dict(length=own["length"], certified=own["certified"])
        g = _shorten_radial(np.array(own["points"]), target)
        if g is not None:
            rec["gradient_own_shortened"] = g
    return rec


def part_c(args):
    level, idx, target, kind = args
    target = np.asarray(target, float)
    starts = []
    for seed in range(6):
        par = cn.ChainParams(steer=True, steer_mode="reweighted", shoot_fallback=False, finish="radial")
        pieces, _ = p1.solve(target, seed=50000 + 100 * seed + idx, total_time=1.0, par=par)
        if pieces is not None:
            starts.append(cn.chain_points(pieces, per_interval=40))
    if not starts:
        return dict(method="gradient from steering", level=level, kind=kind, idx=idx, solved=False, certified=False, steering_starts=0)
    rec = r5.gradient_one((level, idx, list(target), kind), start_points=starts)
    rec["method"] = "gradient from steering"
    rec["steering_starts"] = len(starts)
    return rec


def med(v):
    return float(np.median(v)) if len(v) else None


def main():
    part = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    limit = int(os.environ.get("R6_LIMIT", 10 ** 6))
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    path = os.path.join(RES, "r6_init.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    from multiprocessing import Pool
    t0 = time.time()
    if part == "A":
        jobs = [(r["idx"], r["target"]) for r in n2["records"][:limit]]
        with Pool(procs) as pool:
            recs = pool.map(part_a, jobs, chunksize=1)
        out["A"] = recs
        q = {r["idx"]: r for r in json.load(open(os.path.join(RES, "q3_length.json")))["gradient"]}
        rows = [(r, q[r["idx"]]) for r in recs if r.get("gradient_from_planner") and r.get("planner_shortened") and q[r["idx"]].get("after")]
        print(f"A: planned {sum(r['planned'] for r in recs)}; gradient shortener accepted the planner's design on "
              f"{sum(1 for r in recs if r.get('gradient_from_planner'))}; common with the gradient method's own shortened design: {len(rows)}")
        print("   median length: planner as planned", med([r["plan"]["length"] for r, _ in rows]),
              "| planner shortened", med([r["planner_shortened"]["length"] for r, _ in rows]),
              "| gradient from the planner's design", med([r["gradient_from_planner"]["length"] for r, _ in rows]),
              "| gradient from its own start", med([g["after"]["length"] for _, g in rows]))
        print("   gradient-from-planner shorter than gradient-own on", sum(r["gradient_from_planner"]["length"] < g["after"]["length"] for r, g in rows),
              "; shorter than planner-shortened on", sum(r["gradient_from_planner"]["length"] < r["planner_shortened"]["length"] for r, _ in rows))
    elif part == "B":
        jobs = [(r["idx"], r["target"]) for r in n2["records"][::2][:limit]]
        with Pool(procs) as pool:
            recs = pool.map(part_b, jobs, chunksize=1)
        out["B"] = recs
        rows = [r for r in recs if r.get("gradient_from_planner") and r.get("gradient_own_shortened") and r.get("planner_shortened")]
        print(f"B: {len(recs)} targets; all four designs on {len(rows)}")
        for k in ("plan", "planner_shortened", "gradient_from_planner", "gradient_own", "gradient_own_shortened"):
            print(f"   {k}: median length {med([r[k]['length'] for r in rows])}, certified {sum(r[k]['certified'] for r in rows)}")
    else:
        recs2 = n2["records"][::6][:min(limit, 20)]
        jobs = [(lv, r["idx"], r["target"], kind) for kind in r5.KINDS for lv in rt.LEVELS for r in recs2]
        with Pool(procs) as pool:
            recs = pool.map(part_c, jobs, chunksize=1)
        out["C"] = recs
        base = {(r["kind"], r["level"], r["idx"]) for r in json.load(open(os.path.join(RES, "r5_routing.json")))["gradient"] if r.get("certified")}
        for kind in r5.KINDS:
            for lv in rt.LEVELS:
                g = [r for r in recs if r["kind"] == kind and r["level"] == lv]
                c = {(r["kind"], r["level"], r["idx"]) for r in g if r.get("certified")}
                b = {k for k in base if k[0] == kind and k[1] == lv}
                print(f"   {kind:8s} level {lv}: from steering starts {len(c)}/{len(g)}; random starts {len(b)}; new {len(c - b)}; lost {len(b - c)}")
    if limit > 1000:
        json.dump(out, open(path, "w"))
    print(f"wall {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
