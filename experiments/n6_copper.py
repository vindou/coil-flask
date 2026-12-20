"""N6: does repeated planning under a shrinking length bound approach the
copper optimum?

State-cost construction: accumulated length is carried on every node; a node
is pruned when its length plus the proven lower bound on the copper still
needed, R_min^2 |target - field| / K, exceeds the current bound; a finalised
branch longer than the bound is rejected.  Solve, set the bound just under the
length found, repeat.

Problems with a known optimum: start at the junction of the M6 loop (radius a,
travelling along it), distance floor set to (almost) a, target field purely
along the loop's normal with magnitude K * angle / a.  Continuing the circle
through `angle` has length a * angle, and the proven bound is
R_min^2 |b| / K, 2% below that; so the optimum lies within 2% of a * angle.

Also a few N2 targets under the standard limits, where only the bound is known.

Usage: python3 experiments/n6_copper.py [processes]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import planner as pl  # noqa: E402
import m6_gluing as m6  # noqa: E402
import n1_planner as n1  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
K = 1.0


def shrink(target, lim, par_kwargs, seed, total_time=120.0, per_round=25.0, factor=0.98):
    rng = np.random.default_rng(seed)
    root = m6.junction_state()
    t0 = time.perf_counter()
    bound = float("inf")
    history = []
    best = None
    while time.perf_counter() - t0 < total_time:
        par = pl.PlanParams(max_length=bound, **par_kwargs)
        left = min(per_round, total_time - (time.perf_counter() - t0))
        br, st = pl.plan_restarts(root, np.asarray(target, float), lim=lim, rng=rng, par=par, K=K, total_time=left)
        if br is None:
            history.append(dict(t=time.perf_counter() - t0, bound=bound, solved=False))
            break
        L = br.axial_and_length(K)[1]
        best = br
        history.append(dict(t=time.perf_counter() - t0, bound=bound, solved=True, length=L))
        bound = factor * L
    return best, history


def run_one(job):
    kind, name, target, seed, floor, coast = job
    target = np.asarray(target, float)
    lim = pl.Limits(R_min=floor, R_max=8.0, kappa_max=10.0)
    kw = dict(coast=coast)
    if kind == "arc" and floor > 1.0:
        kw["margin_R"] = 1.0
    br, hist = shrink(target, lim, kw, seed)
    rec = dict(kind=kind, name=name, target=target.tolist(), seed=seed, history=hist, floor=floor, coast=coast,
               bound=float(lim.R_min ** 2 * np.linalg.norm(target) / K),
               arc_length=float(m6.A_RADIUS ** 2 * np.linalg.norm(target) / K) if kind == "arc" else None)
    if br is not None:
        v = n1.verify(br, target, n=2000)
        rec.update(length=v["length"], error_extrap=v["total_error_extrap"], error_2n=v["total_error_2n"],
                   max_curvature=v["max_curvature"], R_min=v["R_range"][0],
                   points=np.round(br.wire(br.sample_taus(12), order=0)[:, :, 0], 4).tolist())
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    jobs = []
    for ang in (0.2, 0.4):
        for floor in (1.6, 0.5):
            for coast in (False, True):
                for seed in (0, 1):
                    jobs.append(("arc", f"arc angle {ang}", [0.0, -K * ang / m6.A_RADIUS, 0.0], seed, floor, coast))
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))["records"]
    for r in [r for r in n2 if r["solved"]][:4]:
        jobs.append(("n2", f"target {r['idx']}", r["target"], 100 + r["idx"], 0.5, False))
    from multiprocessing import Pool
    with Pool(procs) as pool:
        recs = pool.map(run_one, jobs, chunksize=1)
    json.dump(dict(records=recs), open(os.path.join(RES, "n6_copper.json"), "w"))
    for r in recs:
        h = [x for x in r["history"] if x["solved"]]
        tag = f"{r['name']} floor {r['floor']} coast {r['coast']} seed {r['seed']}"
        if not h:
            print(f"  {tag}: not solved (bound {r['bound']:.3f}" + (f", arc {r['arc_length']:.3f})" if r["arc_length"] else ")"))
            continue
        ref = f"bound {r['bound']:.3f}" + (f", arc {r['arc_length']:.3f}" if r["arc_length"] else "")
        print(f"  {tag}: lengths {[round(x['length'], 3) for x in h]} at {[round(x['t']) for x in h]} s; {ref}; "
              f"error {r['error_extrap']:.0e}; max curvature {r['max_curvature']:.2f}")


if __name__ == "__main__":
    main()


def baselines(seeds=4, budget=10.0):
    """The N3 baselines on the arc problems, for comparison (no length tuning)."""
    import n3_baselines as n3
    out = []
    for ang in (0.2, 0.4):
        tgt = [0.0, -K * ang / m6.A_RADIUS, 0.0]
        for name, fn in (("Straight-segment tree", n3.run_A), ("Gradient spline optimisation", n3.run_B)):
            L = []
            for idx in range(seeds):
                r = fn((idx, tgt, budget))
                L.append(float(r["length"]) if r["solved"] else None)
            out.append(dict(angle=ang, arc_length=m6.A_RADIUS * ang, method=name, lengths=L))
    json.dump(out, open(os.path.join(RES, "n6_baselines.json"), "w"))
    return out
