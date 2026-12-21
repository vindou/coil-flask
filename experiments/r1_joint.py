"""R1: joint steering (coilflat.steer.connect_joint) against the two-stage
solve on the benchmark of experiments/r0_bench.py, judged by certified checks.

Usage: python3 experiments/r1_joint.py
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import steer  # noqa: E402
import q1_steer as q1  # noqa: E402
import r0_bench as rb  # noqa: E402

REVIEW = dict(ok={"0.0": 1.0, "0.02": 0.34, "0.05": 0.16, "0.1": 0.063, "0.2": 0.017},
              kmax={"0.02": 15.5, "0.05": 28.4, "0.1": 37.4, "0.2": 79.0}, ms=1.0)


def joint(kn, P0, dP0, field, P1, dP1):
    return steer.connect_joint(kn, P0, dP0, field, P1=P1, dP1=dP1, K=rb.K)[0]


def pts(br, n=14):
    return np.round(br.wire(br.sample_taus(n), order=0)[:, :, 0], 4).tolist()


def main():
    probs = rb.problems()
    rows = rb.run_method("sequential", rb.sequential, probs) + rb.run_method("joint", joint, probs)
    # cost ratio, solver cases, direct Biot-Savart, examples
    ratio, cases, bs, examples = [], {}, [], []
    for pr in probs:
        kn = np.linspace(pr["taus"][0], pr["taus"][-1], rb.KNOTS)
        for off in rb.OFFSETS:
            field = pr["f0"] + off * pr["direction"]
            for fixed in (True, False):
                P1, dP1 = (pr["P"][-1], pr["dP"][-1]) if fixed else (None, None)
                bj, ij = steer.connect_joint(kn, pr["P"][0], pr["dP"][0], field, P1=P1, dP1=dP1)
                bs_, is_ = steer.connect(kn, pr["P"][0], pr["dP"][0], field, P1=P1, dP1=dP1)
                cases[ij["case"]] = cases.get(ij["case"], 0) + 1
                if off > 0:
                    ratio.append(dict(fixed=fixed, offset=off, ratio=ij["cost"] / is_["cost"][-1]))
                if pr["truth"] < 40 and np.abs(bj.P).max() < 50:
                    bs.append(q1.biot_savart_error(bj, field))
                if pr["truth"] < 16 and fixed and off in (0.02, 0.05):
                    from coilflat import planner as pl
                    truth = pl.TauBranch(pr["taus"], pr["P"], pr["dP"])
                    js, jj = rb.judge(bs_, field), rb.judge(bj, field)
                    examples.append(dict(truth=pr["truth"], offset=off, truth_points=pts(truth), sequential=pts(bs_), joint=pts(bj),
                                         ok_sequential=js["certified"], ok_joint=jj["certified"], kmax_sequential=js["kmax"], kmax_joint=jj["kmax"]))
    cert, samp = rb.table(rows, "certified"), rb.table(rows, "sampled")
    out = dict(offsets=rb.OFFSETS, n=len(probs), knots=rb.KNOTS, certified=cert, sampled=samp, review=REVIEW,
               disagree=int(sum(r["sampled"] != r["certified"] for r in rows)), cases=cases,
               cost_ratio={f"{'fixed' if f else 'free'} {o}": float(np.median([r["ratio"] for r in ratio if r["fixed"] == f and r["offset"] == o]))
                           for f in (True, False) for o in rb.OFFSETS[1:]},
               never_costlier=bool(max(r["ratio"] for r in ratio) <= 1 + 1e-9),
               worst_biot_savart=float(max(bs)), n_biot_savart=len(bs), examples=examples, rows=rows)
    json.dump(out, open(os.path.join(rb.RES, "r1_joint.json"), "w"))
    rb.show(cert, "certified check, % within limits")
    print("sampled and certified disagree on", out["disagree"], "of", len(rows))
    print("solver cases", cases, "; joint cost / sequential cost (median):", {k: round(v, 3) for k, v in out["cost_ratio"].items()},
          "; never costlier:", out["never_costlier"])
    print(f"direct Biot-Savart, {len(bs)} joint connections: worst error {max(bs):.1e}")
    both = {}
    for o in rb.OFFSETS:
        s = {r["truth"] for r in rows if r["method"] == "sequential" and r["fixed_end"] and r["offset"] == o and r["certified"]}
        j = {r["truth"] for r in rows if r["method"] == "joint" and r["fixed_end"] and r["offset"] == o and r["certified"]}
        both[o] = (len(s - j), len(j - s))
    print("fixed end: (sequential only, joint only) by offset", both)
    out["only"] = {str(o): v for o, v in both.items()}
    json.dump(out, open(os.path.join(rb.RES, "r1_joint.json"), "w"))


if __name__ == "__main__":
    main()
