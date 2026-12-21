"""R3: joint and reweighted steering inside the chained planner.

The 120 targets under the common requirements (Q2 configuration: clearance in
the tree, fair_check on every finished candidate, 20 s per target), every
finished design then judged by the certified checks (kinked radial lead, as
in the common requirements).  Variants:
  two-stage         Q2's planner (two-stage steering edge, shooting as well)
  joint             the finishing edge solved jointly
  reweighted        joint, then curvature-weighted rounds until within limits
  reweighted+edges  and half of the field-aimed tree extensions made by a
                    free-end steering edge whose field step (at most 0.15)
                    points at the aim
  reweighted+state edges   instead: the sampled edge re-solved by fixed-end
                    steering onto the sampled state, its field moved toward
                    the aim by at most 30% of the edge's own field

Usage: python3 experiments/r3_planner.py [processes] [variant ...]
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
import q2_steer as q2  # noqa: E402
import q4_certify as q4  # noqa: E402

RES = q2.RES
VARIANTS = {"two-stage": dict(steer=True),
            "joint": dict(steer=True, steer_mode="joint"),
            "reweighted": dict(steer=True, steer_mode="reweighted"),
            "reweighted+edges": dict(steer=True, steer_mode="reweighted", p_steer_edge=0.5),
            "reweighted+state edges": dict(steer=True, steer_mode="reweighted", p_steer_edge=0.5, steer_edge_kind="state"),
            "reweighted only": dict(steer=True, steer_mode="reweighted", shoot_fallback=False),
            "reweighted+edges only": dict(steer=True, steer_mode="reweighted", p_steer_edge=0.5, shoot_fallback=False)}
q2.VARIANTS = VARIANTS


def run_one(args):
    variant, idx, target, budget = args
    import coilflat.chain as cn
    import p1_chain as p1
    captured = {}
    orig = p1.solve

    def solve(target, **kw):
        pieces, st = orig(target, **kw)
        captured["pieces"], captured["st"] = pieces, st
        return pieces, st

    p1.solve = solve
    try:
        rec = q2.run_one(args)
    finally:
        p1.solve = orig
    st = captured["st"]
    rec.update(steer_edges_tried=int(st.get("steer_edges_tried", 0)), steer_edges_made=int(st.get("steer_edges_made", 0)))
    if captured["pieces"] is not None:
        x, t = q4.chain_end(captured["pieces"])
        c = q4.certify_design(q4.chain_spans(captured["pieces"]), x, t)
        rec.update(certified=c["certified"], cert_limits=c["limits"], cert_clearance=c["clearance"], kappa_bound=c["kappa_bound"])
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    names = sys.argv[2:] or list(VARIANTS)[:5]
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    limit = int(os.environ.get("R3_LIMIT", len(n2["records"])))
    path = os.path.join(RES, "r3_planner.json")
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
        print(f"{name}: solved {len(s)}/{len(recs)}, certified {sum(r.get('certified', False) for r in s)}; finished by {by}; "
              f"time median {np.median([r['seconds'] for r in s]):.2f} s; length median {np.median([r['length'] for r in s]):.2f}; "
              f"worst field error extrapolated {max(r['error_extrap'] for r in s):.1e}; "
              f"steering solves {sum(r['steer_tried'] for r in recs)}, within limits {sum(r['steer_valid'] for r in recs)}; "
              f"steering edges {sum(r['steer_edges_made'] for r in recs)}/{sum(r['steer_edges_tried'] for r in recs)}; "
              f"wall {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
