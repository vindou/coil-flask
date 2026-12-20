"""P2: reach of the chained planner on the 120 targets of N2.

Same loop, junction, limits and 20 s budget as N2.  Two variants through the
same code: chained (default), and switching off (isolates what chaining adds
over the new shooting finaliser).

Usage: python3 experiments/p2_reach.py [processes] [n_targets]
Writes experiments/results/p2_chain.json and p2_noswitch.json.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import p1_chain as p1  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")


def summarise(name, recs, n2):
    s = [r for r in recs if r["solved"]]
    print(f"{name}: solved {len(s)}/{len(recs)}")
    if not s:
        return
    t = np.array([r["seconds"] for r in s])
    print(f"  time median {np.median(t):.1f} s, 90th pct {np.quantile(t, 0.9):.1f} s; length median {np.median([r['length'] for r in s]):.2f}; "
          f"max curvature median {np.median([r['max_curvature'] for r in s]):.1f}, max {max(r['max_curvature'] for r in s):.2f}; "
          f"R_min min {min(r['R_min'] for r in s):.2f}, R_max max {max(r['R_max'] for r in s):.2f}")
    print(f"  worst field error raw {max(r['error_2n'] for r in s):.1e}, extrapolated {max(r['error_extrap'] for r in s):.1e}; "
          f"worst junction gap {max([g for r in s for g in r['junction_gaps']] or [0]):.0e}, angle {max([g for r in s for g in r['junction_angles']] or [0]):.1e} deg")
    print(f"  pieces per solved design: {np.bincount([r['n_pieces'] for r in s]).tolist()} (index = number of pieces)")
    mag = np.array([np.linalg.norm(r["target"]) for r in recs])
    sol = np.array([r["solved"] for r in recs])
    ty = np.array([r["target"][1] for r in recs])
    print("  by magnitude: " + ", ".join(f"[{lo:.2f},{hi:.2f}) {sol[(mag >= lo) & (mag < hi)].sum()}/{((mag >= lo) & (mag < hi)).sum()}"
                                         for lo, hi in ((0.05, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 0.6))))
    print("  by y component (loop makes -y): " + ", ".join(f"{nm} {sol[m].sum()}/{m.sum()}" for nm, m in
                                                           (("below -0.1", ty < -0.1), ("near 0", np.abs(ty) <= 0.1), ("above 0.1", ty > 0.1))))
    f = [r for r in recs if not r["solved"]]
    if f:
        print(f"  failures {len(f)}: never attempted {sum(r['attempts'] == 0 for r in f)}; best field distance over magnitude, median "
              f"{np.median([r['best_field_distance'] / np.linalg.norm(r['target']) for r in f]):.2f}")


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(n2["records"])
    from multiprocessing import Pool
    for name, fname, kw in (("chained", "p2_chain.json", {}), ("switching off", "p2_noswitch.json", {"p_switch": 0.0})):
        jobs = [(r["idx"], r["target"], n2["budget"], 4000 + r["idx"], kw) for r in n2["records"][:limit]]
        t0 = time.perf_counter()
        with Pool(procs) as pool:
            recs = pool.map(p1.run_one, jobs, chunksize=1)
        json.dump(dict(budget=n2["budget"], records=recs), open(os.path.join(RES, fname), "w"))
        print(f"[{name}] wall {time.perf_counter() - t0:.0f} s")
        summarise(name, recs, n2)


if __name__ == "__main__":
    main()
