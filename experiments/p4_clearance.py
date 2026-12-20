"""P4: clearance inside the chained tree.

(a) Agreement.  Finished chained designs (every output of the shooting step,
    accepted or not, with the tree's clearance off) are given both the cheap
    chain test (ChainClearance.pieces_ok: closed-form distance to the loop,
    tau-window pairs within a chart, all pairs across charts) and the
    all-pairs world-space test (fair_reasons, wire-loop and wire-wire parts).
(b) The 120 targets under the common requirements of P3, with clearance tests
    inside the tree; compared with P3's 52.

Usage: python3 experiments/p4_clearance.py [processes] [n_targets]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import chain as cn  # noqa: E402
from coilflat.clearance import circle_distance  # noqa: E402
from coilflat.fair import fair_check, fair_reasons  # noqa: E402
import m6_gluing as m6  # noqa: E402
import p1_chain as p1  # noqa: E402
import p3_fair as p3  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
LOOP = circle_distance([0, 0, 0], [0, 1, 0], m6.A_RADIUS)


def make_clearance():
    return cn.ChainClearance(D=0.10, skip=0.30, obstacles=(LOOP,))


def agreement_one(args):
    idx, target, budget = args
    clr = make_clearance()
    rows = []

    def accept(pieces):
        t0 = time.perf_counter()
        ok_c, why_c, npairs = clr.pieces_ok(pieces)
        t_c = time.perf_counter() - t0
        pts = cn.chain_points(pieces, per_interval=30)
        t0 = time.perf_counter()
        r = fair_reasons(pts)
        t_f = time.perf_counter() - t0
        full = not (r & {"wire-loop", "wire-wire"})
        rows.append(dict(cheap=ok_c, full=full, pairs=npairs, all_pairs=len(pts) * (len(pts) - 1) // 2,
                         t_cheap=t_c, t_full=t_f, n_pieces=len(pieces), reasons=sorted(r)))
        return False                                   # keep collecting

    p1.solve(np.asarray(target, float), seed=4000 + idx, total_time=budget, par=cn.ChainParams(accept=accept))
    return rows


def run_one(args):
    idx, target, budget = args[:3]
    extra = args[3] if len(args) > 3 else {}
    reasons = {}

    def accept(pieces):
        ok, why = fair_check(cn.chain_points(pieces, per_interval=60))
        reasons[why or "ok"] = reasons.get(why or "ok", 0) + 1
        return ok

    target = np.asarray(target, float)
    par = cn.ChainParams(accept=accept, clearance=make_clearance(), **extra)
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=budget, par=par)
    rec = dict(idx=idx, target=target.tolist(), solved=pieces is not None, seconds=float(st["seconds"]), reasons=reasons,
               attempts=st["attempts"], clearance_pairs=int(st.get("clearance_pairs", 0)),
               clearance_rejected_edges=int(st.get("clearance_rejected_edges", 0)), edges_tried=int(st.get("edges_tried", 0)),
               lead_skipped=int(st.get("lead_skipped", 0)))
    if pieces is not None:
        v = p1.verify(pieces, target)
        pts = cn.chain_points(pieces, per_interval=60)
        rec.update(p3.metrics(pts, target))
        rec.update(length=v["length"], error_2n=v["error_2n"], error_extrap=v["error_extrap"], n_pieces=len(pieces),
                   geometry=p1.geometry(pieces))
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(n2["records"])
    from multiprocessing import Pool
    jobs_a = [(r["idx"], r["target"], 8.0) for r in n2["records"][: min(limit, 36)]]
    with Pool(procs) as pool:
        rows = [x for part in pool.map(agreement_one, jobs_a, chunksize=1) for x in part]
    if rows:
        cheap = np.array([r["cheap"] for r in rows]); full = np.array([r["full"] for r in rows])
        multi = np.array([r["n_pieces"] > 1 for r in rows])
        print(f"(a) {len(rows)} finished designs ({int(multi.sum())} with more than one piece)")
        print(f"    all-pairs accepts {int(full.sum())}, cheap test accepts {int(cheap.sum())}; agree on {int((cheap == full).sum())}; "
              f"cheap accepts but all-pairs rejects {int((cheap & ~full).sum())}; cheap rejects but all-pairs accepts {int((~cheap & full).sum())}")
        print(f"    on multi-piece designs: agree on {int((cheap == full)[multi].sum())} of {int(multi.sum())}")
        print(f"    pair tests: cheap {sum(r['pairs'] for r in rows)}, all-pairs {sum(r['all_pairs'] for r in rows)}; "
              f"time: cheap {sum(r['t_cheap'] for r in rows):.3f} s, all-pairs {sum(r['t_full'] for r in rows):.3f} s")
    jobs = [(r["idx"], r["target"], n2["budget"]) for r in n2["records"][:limit]]
    t0 = time.perf_counter()
    with Pool(procs) as pool:
        recs = pool.map(run_one, jobs, chunksize=1)
    json.dump(dict(budget=n2["budget"], agreement=rows, records=recs), open(os.path.join(RES, "p4_clearance.json"), "w"))
    s = [r for r in recs if r["solved"]]
    why = {}
    for r in recs:
        for k, v in r["reasons"].items():
            why[k] = why.get(k, 0) + v
    print(f"(b) with clearance in the tree: solved {len(s)}/{len(recs)}; wall {time.perf_counter() - t0:.0f} s")
    if s:
        print(f"    time median {np.median([r['seconds'] for r in s]):.1f} s; length median {np.median([r['length'] for r in s]):.2f}; "
              f"worst field error raw {max(r['error_2n'] for r in s):.1e} extrapolated {max(r['error_extrap'] for r in s):.1e}; "
              f"pieces {np.bincount([r['n_pieces'] for r in s]).tolist()}")
    print(f"    fair-check outcomes on finished candidates: {why}")
    print(f"    edges rejected in the tree for clearance: {sum(r['clearance_rejected_edges'] for r in recs)} of {sum(r['edges_tried'] for r in recs)} tried; "
          f"pair tests in the tree {sum(r['clearance_pairs'] for r in recs)}")
    if os.path.exists(os.path.join(RES, "p3_chain.json")):
        old = {r["idx"]: r["solved"] for r in json.load(open(os.path.join(RES, "p3_chain.json")))["records"]}
        print(f"    against P3 (clearance only at the end): P3 {sum(old[r['idx']] for r in recs)}; both {sum(r['solved'] and old[r['idx']] for r in recs)}; "
              f"only now {sum(r['solved'] and not old[r['idx']] for r in recs)}; only P3 {sum((not r['solved']) and old[r['idx']] for r in recs)}")


if __name__ == "__main__":
    main()
