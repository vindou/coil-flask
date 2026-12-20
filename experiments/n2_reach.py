"""N2: reach and cost of the tree planner.

Targets: segment fields after the M6 loop, magnitude uniform in [0.05, 0.6],
direction uniform on the sphere.  Each target gets one run with a fixed time
budget.  Every solved design is verified by Biot-Savart on a polyline of the
whole wire at two resolutions.

Usage: python3 experiments/n2_reach.py [n_targets] [budget_seconds] [processes]
Writes experiments/results/n2_reach.json (targets and outcomes, reused by N3).
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

OUT = os.path.join(os.path.dirname(__file__), "results", "n2_reach.json")


def make_targets(n, seed=2026):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    mag = rng.uniform(0.05, 0.6, size=n)
    return d * mag[:, None]


def run_one(args):
    idx, target, budget = args
    import n1_planner as n1
    target = np.asarray(target)
    t0 = time.perf_counter()
    br, st = n1.solve(target, seed=1000 + idx, total_time=budget)
    rec = dict(idx=idx, target=target.tolist(), magnitude=float(np.linalg.norm(target)),
               solved=br is not None, seconds=st["seconds"], trees=st["trees"], nodes=st["nodes"],
               edges_tried=st["edges_tried"], edges_valid=st["edges_valid"], attempts=st["attempts"],
               best_field_distance=float(st["best_field_distance"]))
    if br is not None:
        v = n1.verify(br, target, n=2000)
        rec.update(length=v["length"], R_min=v["R_range"][0], R_max=v["R_range"][1],
                   max_curvature=v["max_curvature"], length_bound=v["length_bound"],
                   error_n=v["total_error_n"], error_2n=v["total_error_2n"],
                   error_extrap=v["total_error_extrap"], knots=st["knots"],
                   junction_gap=v["junction_gap"], junction_angle=v["junction_tangent_angle_deg"],
                   taus=br.taus.tolist(), P=br.P.tolist(), dP=br.dP.tolist())
    rec["wall"] = time.perf_counter() - t0
    return rec


def summarise(recs):
    solved = [r for r in recs if r["solved"]]
    print(f"targets {len(recs)}, solved {len(solved)} ({len(solved) / len(recs):.0%})")
    if solved:
        t = np.array([r["seconds"] for r in solved])
        ratio = np.array([r["length"] / r["length_bound"] for r in solved])
        print(f"time to solve: median {np.median(t):.1f} s, 90th pct {np.quantile(t, 0.9):.1f} s")
        print(f"nodes: median {np.median([r['nodes'] for r in solved]):.0f}; "
              f"finalisation attempts: median {np.median([r['attempts'] for r in solved]):.0f}")
        print(f"length / bound: median {np.median(ratio):.1f}, min {ratio.min():.1f}, max {ratio.max():.1f}")
        print(f"max curvature: median {np.median([r['max_curvature'] for r in solved]):.1f}; "
              f"R_min: min {min(r['R_min'] for r in solved):.2f}")
        print(f"worst field error: raw 2n {max(r['error_2n'] for r in solved):.1e}, "
              f"extrapolated {max(r['error_extrap'] for r in solved):.1e}")
    print("\nby magnitude:")
    for lo, hi in ((0.05, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 0.6)):
        g = [r for r in recs if lo <= r["magnitude"] < hi]
        s = [r for r in g if r["solved"]]
        if g:
            extra = (f", median length/bound {np.median([r['length'] / r['length_bound'] for r in s]):.1f}"
                     if s else "")
            print(f"  [{lo:.2f}, {hi:.2f}): {len(s)}/{len(g)} solved{extra}")
    print("by direction of the target's y component (a segment continuing the loop makes -y):")
    for name, test in (("b_y < -0.1", lambda r: r["target"][1] < -0.1),
                       ("|b_y| <= 0.1", lambda r: abs(r["target"][1]) <= 0.1),
                       ("b_y > 0.1", lambda r: r["target"][1] > 0.1)):
        g = [r for r in recs if test(r)]
        s = [r for r in g if r["solved"]]
        if g:
            print(f"  {name}: {len(s)}/{len(g)} solved")
    failed = [r for r in recs if not r["solved"]]
    if failed:
        never = [r for r in failed if r["attempts"] == 0]
        print(f"\nfailures: {len(failed)}; never reached the goal region (0 finalisation attempts): {len(never)}; "
              f"reached it but no attempt met the limits: {len(failed) - len(never)}")
        print(f"  best field distance over target magnitude, failures: median "
              f"{np.median([r['best_field_distance'] / r['magnitude'] for r in failed]):.2f}")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) // 2)
    targets = make_targets(n)
    jobs = [(i, targets[i].tolist(), budget) for i in range(n)]
    t0 = time.perf_counter()
    if procs > 1:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            recs = pool.map(run_one, jobs, chunksize=1)
    else:
        recs = [run_one(j) for j in jobs]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(dict(budget=budget, processes=procs, records=recs), fh)
    print(f"budget {budget} s per target, {procs} processes, wall {time.perf_counter() - t0:.0f} s")
    summarise(recs)


if __name__ == "__main__":
    main()
