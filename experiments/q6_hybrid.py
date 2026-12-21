"""Q6: hybrid pipeline (an experiment, not a replacement of the main line).

  1. global stage: gradient spline optimisation in world coordinates (P3), refitted as a smooth spline
  2. conversion:   coilflat.convert.curve_to_pieces cuts the curve into tau-gauge pieces, choosing at
                   each cut the chart that holds the longest stretch
  3. restore:      multiple shooting makes junctions continuous and the field exact
  4. shorten:      multishoot.shorten, keeping the common requirements

Run on the 120 free-space targets and on the cluttered problems of Q5 (16 and 32 balls, 40 targets each).
Lengths are compared with Q3 (gradient shortened as a spline; chained planner with steering, shortened).

Usage: python3 experiments/q6_hybrid.py [processes] [free|clutter|all]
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
from coilflat import convert as cv  # noqa: E402
from coilflat import multishoot as ms  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.fair import fair_check  # noqa: E402
import n3_baselines as n3  # noqa: E402
import p1_chain as p1  # noqa: E402
import p3_fair as p3  # noqa: E402
import q3_length as q3  # noqa: E402
import q5_clutter as q5  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
K = 1.0
LIM = pl.Limits()
SHORTEN_SECONDS = float(os.environ.get("Q6_SHORTEN_SECONDS", 40.0))


def hybrid_from_points(points, target, ok_points, rec):
    """Stages 2 to 4 from a world-space design.  ok_points: polyline -> bool (the requirements)."""
    t0 = time.perf_counter()
    x = q3.shorten_spline(np.asarray(points), target, ok_points, rounds=0, time_limit=20.0)
    rec["refit"] = x is not None
    if x is None:
        return None
    curve = q3.curve(x, 2000)
    rec["length_gradient"] = float(q3.geometry(curve)[0])
    pieces = cv.curve_to_pieces(curve, first_tangent=n3.T0)
    rec["converted"] = pieces is not None
    if pieces is None:
        return None
    rec["n_pieces"] = len(pieces)
    fit = cn.chain_points(pieces, per_interval=20)
    rec["fit_gap"] = float(np.max(np.min(np.linalg.norm(fit[:, None, :] - curve[None, ::5, :], axis=2), axis=1)))
    pb = ms.Problem(pieces, target, LIM, K=K)
    info = {}
    rec["restored"] = bool(pb.solve(time_limit=20.0, info=info))
    rec["restore_iterations"] = info.get("iterations")
    if not rec["restored"]:
        rec["restore_why"] = info.get("why")
        return None
    cur = pb.pieces()
    accept = lambda pc: ok_points(cn.chain_points(pc, per_interval=60))          # noqa: E731
    rec["valid"] = bool(accept(cur))
    rec["length_converted"] = cn.chain_length(cur, K)
    rec["seconds_convert"] = time.perf_counter() - t0
    if not rec["valid"]:
        return None
    t1 = time.perf_counter()
    sp = ms.shorten(cur, target, LIM, K=K, accept=accept, length_weight=1.0, time_limit=SHORTEN_SECONDS)
    rec["seconds_shorten"] = time.perf_counter() - t1
    final = sp if sp is not None else cur
    v = p1.verify(final, target)
    rec.update(length=v["length"], error_2n=v["error_2n"], error_extrap=v["error_extrap"], max_curvature=v["max_curvature"],
               R_min=v["R_min"], worst_junction_gap=max(v["junction_gaps"]) if v.get("junction_gaps") else 0.0,
               still_valid=bool(accept(final)), geometry=p1.geometry(final),
               gradient_points=np.round(curve[::14], 4).tolist())
    return final


def free_one(args):
    idx, target, budget = args
    target = np.asarray(target, float)
    r = p3.run_gradient((idx, list(target), budget))
    rec = dict(idx=idx, target=target.tolist(), gradient_solved=r["solved"], seconds_gradient=r["seconds"])
    if r["solved"]:
        hybrid_from_points(r["points"], target, lambda pts: fair_check(pts)[0], rec)
    return rec


def clutter_one(args):
    level, idx, target, budget = args
    target = np.asarray(target, float)
    balls = q5.make_env(level, idx)
    g = q5.gradient_one(("gradient", level, idx, target, budget))
    rec = dict(level=level, idx=idx, target=target.tolist(), gradient_solved=g["solved"], seconds_gradient=g["seconds"], balls=g["balls"])
    if g["solved"]:
        ok = lambda pts: bool(fair_check(pts)[0] and q5.balls_ok(pts, balls)[0])    # noqa: E731
        # q5 keeps a thinned polyline; rerun to get the full one
        n3.objective = q5._ORIG_OBJECTIVE
        hybrid_from_points(np.array(g["points"]), target, ok, rec)
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    limit = int(os.environ.get("Q6_LIMIT", 10 ** 6))
    path = os.path.join(RES, "q6_hybrid.json")
    out = json.load(open(path)) if os.path.exists(path) and limit > 1000 else {}
    from multiprocessing import Pool
    with Pool(procs) as pool:
        if part in ("free", "all"):
            out["free"] = pool.map(free_one, [(r["idx"], r["target"], n2["budget"]) for r in n2["records"][:limit]], chunksize=1)
        if part in ("clutter", "all"):
            out["clutter"] = pool.map(clutter_one, [(lv, r["idx"], r["target"], n2["budget"]) for lv in (3, 4) for r in n2["records"][::3][:limit]], chunksize=1)
    if limit > 1000:
        json.dump(out, open(path, "w"))
    for name in ("free", "clutter"):
        R = out.get(name)
        if not R:
            continue
        s = [r for r in R if r.get("length") is not None]
        print(f"{name}: {len(R)} problems; gradient solved {sum(r['gradient_solved'] for r in R)}, refitted {sum(bool(r.get('refit')) for r in R)}, "
              f"converted {sum(bool(r.get('converted')) for r in R)}, restored {sum(bool(r.get('restored')) for r in R)}, "
              f"valid {sum(bool(r.get('valid')) for r in R)}, final {len(s)}; length gradient {np.median([r['length_gradient'] for r in s]):.2f} "
              f"-> converted {np.median([r['length_converted'] for r in s]):.2f} -> shortened {np.median([r['length'] for r in s]):.2f}; "
              f"pieces median {np.median([r['n_pieces'] for r in s]):.0f}; worst field error {max(r['error_extrap'] for r in s):.1e}", flush=True)
    return out


if __name__ == "__main__":
    main()
