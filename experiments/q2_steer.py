"""Q2: linear steering inside the chained planner.

The 120 targets under the common requirements (P3/P4 configuration: clearance
in the tree, fair_check on every finished candidate, 20 s per target), with:
  shoot        the P4 planner (finish by shooting on all edge controls)
  steer+shoot  a steering edge from every new node within 0.3 of the target
               field, and the shooting attempt as before
  steer        steering edges only

Usage: python3 experiments/q2_steer.py [processes] [variant ...]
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
import p1_chain as p1  # noqa: E402
import p3_fair as p3  # noqa: E402
import p4_clearance as p4  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
VARIANTS = {"shoot": dict(), "steer+shoot": dict(steer=True), "steer": dict(steer=True, shoot_fallback=False)}


def run_one(args):
    variant, idx, target, budget = args
    target = np.asarray(target, float)
    reasons = {}

    def accept(pieces):
        ok, why = fair_check(cn.chain_points(pieces, per_interval=60))
        reasons[why or "ok"] = reasons.get(why or "ok", 0) + 1
        return ok

    par = cn.ChainParams(accept=accept, clearance=p4.make_clearance(), **VARIANTS[variant])
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=budget, par=par)
    rec = dict(variant=variant, idx=idx, target=target.tolist(), solved=pieces is not None, seconds=float(st["seconds"]),
               reasons=reasons, trees=st["trees"], nodes=st["nodes"], finished_by=st.get("finished_by"),
               steer_tried=int(st.get("steer_tried", 0)), steer_valid=int(st.get("steer_valid", 0)),
               steer_rejected=int(st.get("steer_rejected_by_accept", 0)), shoot_attempts=int(st["attempts"]))
    if pieces is not None:
        v = p1.verify(pieces, target)
        pts = cn.chain_points(pieces, per_interval=60)
        rec.update(p3.metrics(pts, target))
        rec.update(length=v["length"], error_2n=v["error_2n"], error_extrap=v["error_extrap"], max_curvature=v["max_curvature"],
                   R_min=v["R_min"], R_max=v["R_max"], n_pieces=len(pieces), geometry=p1.geometry(pieces))
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    names = sys.argv[2:] or list(VARIANTS)
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    limit = int(os.environ.get("Q2_LIMIT", len(n2["records"])))
    path = os.path.join(RES, "q2_steer.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    from multiprocessing import Pool
    for name in names:
        jobs = [(name, r["idx"], r["target"], n2["budget"]) for r in n2["records"][:limit]]
        t0 = time.perf_counter()
        with Pool(procs) as pool:
            recs = pool.map(run_one, jobs, chunksize=1)
        out[name] = recs
        json.dump(out, open(path, "w"))
        s = [r for r in recs if r["solved"]]
        by = {}
        for r in s:
            by[r["finished_by"]] = by.get(r["finished_by"], 0) + 1
        print(f"{name}: solved {len(s)}/{len(recs)}; finished by {by}; time median {np.median([r['seconds'] for r in s]):.2f} s; "
              f"length median {np.median([r['length'] for r in s]):.2f}; worst field error raw {max(r['error_2n'] for r in s):.1e} "
              f"extrapolated {max(r['error_extrap'] for r in s):.1e}; max curvature {max(r['max_curvature'] for r in s):.2f}; "
              f"steering solves {sum(r['steer_tried'] for r in recs)}, within limits {sum(r['steer_valid'] for r in recs)}, "
              f"rejected by requirements {sum(r['steer_rejected'] for r in recs)}; wall {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
