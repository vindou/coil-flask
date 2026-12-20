"""N5: clearance inside the tree planner.

(a) All-pairs clearance check (the M7 ground truth) on the designs N2 produced
    with no clearance: how many would be rejected, and does the planner's
    cheap test (coilflat.clearance.Clearance.branch_ok) agree with it?
(b) The N2 targets again with clearance switched on inside the tree: success
    rate and time, and an all-pairs check of every accepted design.

Clearance D = 0.10 between non-adjacent wire, arc length 0.30 exempt around
shared points; fixed obstacle = the loop (closed-form distance to a circle);
radial lead from the branch end.

Usage: python3 experiments/n5_clearance.py [processes] [n_targets]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import planner as pl  # noqa: E402
from coilflat.clearance import Clearance, circle_distance  # noqa: E402
import m6_gluing as m6  # noqa: E402
import m7_selfint as m7  # noqa: E402
import n1_planner as n1  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")


def make_clearance():
    return Clearance(D=m7.D, skip=m7.SKIP, obstacles=[circle_distance([0, 0, 0], [0, 1, 0], m6.A_RADIUS)], lead_to=6.0)


def all_pairs(br):
    """Ground truth from M7: all-pairs on the segment, polyline tests against loop and lead."""
    g = m7.geometry(br)
    bad = m7.other_pieces(g)
    ok_self, n = m7.self_full(g)
    if not ok_self:
        bad.add("own wire")
    return (not bad), sorted(bad), n


def part_a():
    recs = json.load(open(os.path.join(RES, "n2_reach.json")))["records"]
    clr = make_clearance()
    rows = []
    for r in recs:
        if not r["solved"]:
            continue
        br = pl.TauBranch(r["taus"], r["P"], r["dP"])
        t0 = time.perf_counter(); ok_full, why, n_full = all_pairs(br); t_full = time.perf_counter() - t0
        t0 = time.perf_counter(); ok_fast, why_fast, n_fast = clr.branch_ok(br); t_fast = time.perf_counter() - t0
        rows.append(dict(idx=r["idx"], full=ok_full, fast=ok_fast, why=why, why_fast=why_fast,
                         pairs_full=n_full, pairs_fast=n_fast, t_full=t_full, t_fast=t_fast))
    return rows


def run_one(args):
    idx, target, budget = args
    target = np.asarray(target)
    par = pl.PlanParams(clearance=make_clearance())
    br, st = n1.solve(target, seed=1000 + idx, par=par, total_time=budget)
    rec = dict(idx=idx, target=target.tolist(), solved=br is not None,
               **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in st.items()})
    if br is not None:
        v = n1.verify(br, target, n=2000)
        ok_full, why, n_full = all_pairs(br)
        rec.update(length=v["length"], max_curvature=v["max_curvature"], R_min=v["R_range"][0],
                   error_extrap=v["total_error_extrap"], error_2n=v["total_error_2n"],
                   all_pairs_ok=ok_full, all_pairs_why=why,
                   points=np.round(br.wire(br.sample_taus(12), order=0)[:, :, 0], 4).tolist(),
                   taus=br.taus.tolist(), P=br.P.tolist(), dP=br.dP.tolist())
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(n2["records"])
    a = part_a()
    print(f"(a) N2 designs planned without clearance: {len(a)}")
    print(f"    all-pairs check accepts {sum(r['full'] for r in a)}; cheap test accepts {sum(r['fast'] for r in a)}")
    print(f"    agree on {sum(r['full'] == r['fast'] for r in a)}; cheap accepts but all-pairs rejects: "
          f"{sum(r['fast'] and not r['full'] for r in a)}; cheap rejects but all-pairs accepts: {sum(r['full'] and not r['fast'] for r in a)}")
    why = {}
    for r in a:
        for w in r["why"]:
            why[w] = why.get(w, 0) + 1
    print(f"    all-pairs rejection reasons: {why}")
    print(f"    pair tests: all-pairs {sum(r['pairs_full'] for r in a)}, cheap {sum(r['pairs_fast'] for r in a)}; "
          f"time: all-pairs {sum(r['t_full'] for r in a):.3f} s, cheap {sum(r['t_fast'] for r in a):.3f} s")
    jobs = [(r["idx"], r["target"], n2["budget"]) for r in n2["records"][:limit]]
    t0 = time.perf_counter()
    if procs > 1:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            recs = pool.map(run_one, jobs, chunksize=1)
    else:
        recs = [run_one(j) for j in jobs]
    json.dump(dict(budget=n2["budget"], part_a=a, records=recs), open(os.path.join(RES, "n5_clearance.json"), "w"))
    s = [r for r in recs if r["solved"]]
    base = {r["idx"]: r["solved"] for r in n2["records"]}
    print(f"(b) with clearance in the tree: solved {len(s)}/{len(recs)} (without clearance, N2: {sum(base[r['idx']] for r in recs)}); wall {time.perf_counter() - t0:.0f} s")
    if s:
        print(f"    time median {np.median([r['seconds'] for r in s]):.1f} s; length median {np.median([r['length'] for r in s]):.2f}; "
              f"max curvature median {np.median([r['max_curvature'] for r in s]):.1f}")
        print(f"    all-pairs check of accepted designs: {sum(r['all_pairs_ok'] for r in s)} pass, {sum(not r['all_pairs_ok'] for r in s)} fail "
              f"{[r['all_pairs_why'] for r in s if not r['all_pairs_ok']]}")
        print(f"    worst field error: raw {max(r['error_2n'] for r in s):.1e}, extrapolated {max(r['error_extrap'] for r in s):.1e}")
    print(f"    edges rejected for clearance: {sum(r['clearance_rejected_edges'] for r in recs)} of {sum(r['edges_tried'] for r in recs)} tried; "
          f"finished branches rejected: {sum(r['clearance_rejected_final'] for r in recs)}; pair tests {sum(r['clearance_pair_tests'] for r in recs)}")
    both = sum(1 for r in recs if r["solved"] and base[r["idx"]])
    print(f"    solved both with and without clearance: {both}; only with: {sum(1 for r in recs if r['solved'] and not base[r['idx']])}; "
          f"only without: {sum(1 for r in recs if not r['solved'] and base[r['idx']])}")


if __name__ == "__main__":
    main()
