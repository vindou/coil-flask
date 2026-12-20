"""P5: the radial lead.

The lead is a straight radial wire from the end of the design out to distance
6; it adds no field, but it must clear the rest by 0.10.  After P4 it was the
largest cause of rejected finished designs.  The lead stays radial here (the
common requirements of P3 assume it), so what the planner can choose is where
and how the wire ends.

Variants, all with P4's clearance in the tree and the common acceptance test:
  precheck   before the final correction, skip nodes whose radial lead would
             not clear the loop and the branch
  outward    precheck, and also require the wire to end with a radial tangent
             component of at least 0 (not heading inward)

Usage: python3 experiments/p5_lead.py [processes] [n_targets]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import p4_clearance as p4  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
VARIANTS = (("precheck", dict(lead_precheck=True)), ("outward", dict(lead_precheck=True, lead_min_radial=0.0)))


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(n2["records"])
    base = {r["idx"]: r for r in json.load(open(os.path.join(RES, "p4_clearance.json")))["records"]}
    from multiprocessing import Pool
    out = {}
    for name, kw in VARIANTS:
        jobs = [(r["idx"], r["target"], n2["budget"], kw) for r in n2["records"][:limit]]
        t0 = time.perf_counter()
        with Pool(procs) as pool:
            recs = pool.map(p4.run_one, jobs, chunksize=1)
        out[name] = recs
        s = [r for r in recs if r["solved"]]
        why = {}
        for r in recs:
            for k, v in r["reasons"].items():
                why[k] = why.get(k, 0) + v
        print(f"{name}: solved {len(s)}/{len(recs)}; wall {time.perf_counter() - t0:.0f} s")
        if s:
            print(f"  time median {np.median([r['seconds'] for r in s]):.1f} s; length median {np.median([r['length'] for r in s]):.2f}; "
                  f"worst field error raw {max(r['error_2n'] for r in s):.1e} extrapolated {max(r['error_extrap'] for r in s):.1e}")
        print(f"  fair-check outcomes on finished candidates: {why}; nodes skipped by the lead test: {sum(r['lead_skipped'] for r in recs)}")
        print(f"  against P4: P4 {sum(base[r['idx']]['solved'] for r in recs)}; both {sum(r['solved'] and base[r['idx']]['solved'] for r in recs)}; "
              f"only now {sum(r['solved'] and not base[r['idx']]['solved'] for r in recs)}; only P4 {sum((not r['solved']) and base[r['idx']]['solved'] for r in recs)}")
    json.dump(dict(budget=n2["budget"], **out), open(os.path.join(RES, "p5_lead.json"), "w"))


if __name__ == "__main__":
    main()
