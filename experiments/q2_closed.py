"""Q2: can linear steering close a coil?

Closing needs the last stretch of wire to end at the start state (position
and tangent) and to supply whatever field is still missing: a fixed-end
connection.  For chains built by the P6 search, replace the tail of the last
piece (from each of its knots) by steer.connect with the end fixed at the
start state as the last chart sees it, and count how many meet the limits.

Usage: python3 experiments/q2_closed.py [n_tasks]
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import chain as cn  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat import steer  # noqa: E402
import p6_closed as p6  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    tot = dict(tasks=n, chains=0, chart_can_hold_closure=0, connections=0, exact=0, within_limits=0, tasks_closed=0)
    kmax = []
    for idx in range(n):
        rng = np.random.default_rng(9000 + idx)
        task = p6.make_task(rng)
        closed = False
        for _ in range(6):
            out = p6.build_chain(task, rng, time_limit=5)
            if out is None:
                continue
            tot["chains"] += 1
            pieces = cn.rebuild(out[0], out[1])
            ch, br = pieces[-1]
            dirn = np.sign(br.taus[-1] - br.taus[0])
            try:
                tau1, P1, dP1, d1, rate = ch.root(task["x0"], task["t0"])
            except ValueError:
                continue
            if rate <= 0 or d1 != dirn:
                continue
            before = cn.chain_field(pieces[:-1], p6.K) if len(pieces) > 1 else np.zeros(3)
            held = False
            for k in range(len(br.taus) - 1):
                if (tau1 - br.taus[k]) * dirn <= 0.02 * br.taus[k]:
                    continue
                held = True
                head = pl.TauBranch(br.taus[:k + 1], br.P[:k + 1], br.dP[:k + 1]) if k > 0 else None
                done = before + (ch.field_to_world(head.field(p6.K)) if head is not None else 0.0)
                fc = ch.field_to_chart(task["target"] - done)
                c, info = steer.connect(np.linspace(br.taus[k], tau1, 8), br.P[k], br.dP[k], fc, P1=np.asarray(P1), dP1=np.asarray(dP1), K=p6.K)
                tot["connections"] += 1
                if info["residual"] < 1e-8:
                    tot["exact"] += 1
                    with np.errstate(all="ignore"):
                        g = c.geometry_summary(per_interval=200)
                    kmax.append(float(g[2]))
                    if c.limits_ok(p6.LIM, per_interval=200):
                        tot["within_limits"] += 1
                        closed = True
            tot["chart_can_hold_closure"] += held
        tot["tasks_closed"] += closed
    tot["median_curvature"] = float(np.median(kmax)) if kmax else None
    tot["min_curvature"] = float(np.min(kmax)) if kmax else None
    json.dump(tot, open(os.path.join(RES, "q2_closed.json"), "w"))
    print(tot)


if __name__ == "__main__":
    main()
