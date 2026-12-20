"""N2b: why do targets fail?

Estimates the set of segment fields the tree can reach at all, by growing
exploration trees with no goal (random-field and random-state steps only) and
collecting the field of every node.  Then, for each N2 target, the distance
from the target to the nearest reached field separates two kinds of failure:
  out of reach   no node of any exploration tree comes near the target
  planner        the target is inside the reached set but the run failed
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import planner as pl  # noqa: E402
import m6_gluing as m6  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results", "n2_reach.json")


def explore(n_trees=5, nodes=4000, seed=0):
    F, L, T = [], [], []
    for k in range(n_trees):
        par = pl.PlanParams(greedy=0.0, field_rrt=0.6, max_nodes=nodes, max_attempts=0,
                            time_limit=60.0, keep_tree=True)
        _, st = pl.plan_tree(m6.junction_state(), np.zeros(3), rng=np.random.default_rng(seed + k), par=par)
        F.append(st["tree"]["field"]); L.append(st["tree"]["L"]); T.append(st["tree"]["tau"])
    return np.vstack(F), np.concatenate(L), np.concatenate(T)


def main():
    recs = json.load(open(RES))["records"]
    F, L, T = explore()
    print(f"exploration: {len(F)} nodes; field box x [{F[:,0].min():.2f}, {F[:,0].max():.2f}] "
          f"y [{F[:,1].min():.2f}, {F[:,1].max():.2f}] z [{F[:,2].min():.2f}, {F[:,2].max():.2f}]; "
          f"max length {L.max():.2f}")
    mags = np.linalg.norm(F, axis=1)
    print(f"reached field magnitude: median {np.median(mags):.2f}, 90th pct {np.quantile(mags, 0.9):.2f}, max {mags.max():.2f}")
    # reach by direction: largest magnitude reached within 20 degrees of each axis direction
    for name, d in (("+x", [1, 0, 0]), ("-x", [-1, 0, 0]), ("+y", [0, 1, 0]), ("-y", [0, -1, 0]),
                    ("+z", [0, 0, 1]), ("-z", [0, 0, -1])):
        d = np.array(d, float)
        cos = (F @ d) / np.maximum(mags, 1e-12)
        m = cos > np.cos(np.deg2rad(20))
        print(f"  towards {name}: {m.sum():5d} nodes, largest magnitude {mags[m].max() if m.any() else 0:.2f}")
    tg = np.array([r["target"] for r in recs])
    near = np.array([np.linalg.norm(F - t, axis=1).min() for t in tg])
    mag = np.linalg.norm(tg, axis=1)
    solved = np.array([r["solved"] for r in recs])
    attempts = np.array([r["attempts"] for r in recs])
    rel = near / mag
    print("\nnearest reached field, relative to target magnitude:")
    for lo, hi in ((0, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 10)):
        m = (rel >= lo) & (rel < hi)
        if m.any():
            print(f"  [{lo}, {hi}): {m.sum():3d} targets, solved {solved[m].sum():3d} ({solved[m].mean():.0%})")
    inside = rel < 0.15
    print(f"\nfailures: {int((~solved).sum())}")
    print(f"  out of reach (nearest reached field farther than 15% of the magnitude): {int((~solved & ~inside).sum())}")
    print(f"  inside the reached set but not solved: {int((~solved & inside).sum())}"
          f" (of which {int((~solved & inside & (attempts > 0)).sum())} made finalisation attempts)")
    print(f"solved though classed out of reach: {int((solved & ~inside).sum())}")
    print("\nsuccess by magnitude among targets inside the reached set:")
    for lo, hi in ((0.05, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 0.6)):
        m = inside & (mag >= lo) & (mag < hi)
        if m.any():
            print(f"  [{lo:.2f}, {hi:.2f}): {solved[m].sum()}/{m.sum()}")
    # length needed: for solved targets, compare to shortest exploration node near the same field
    return F, near


if __name__ == "__main__":
    main()
