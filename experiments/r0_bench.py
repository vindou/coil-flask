"""R0: the fixed-end steering benchmark of the second review, as a reusable
problem set, with the sequential solver's baseline under sampled and
certified checks.

The problems are those of experiments/q1_steer.py (same generator and seed):
300 reference pieces, half run backwards; each asks for a connection from the
piece's start state over its tau span, on eight uniform knots, with the
piece's field plus an offset of size 0, 0.02, 0.05, 0.10 or 0.20 in a random
direction; the end state is free or fixed to the reference piece's.

Usage: python3 experiments/r0_bench.py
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
from coilflat import certify as ce  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat import steer  # noqa: E402
import q1_steer as q1  # noqa: E402

RES = q1.RES
K = 1.0
LIM = q1.LIM
OFFSETS = q1.OFFSETS
KNOTS = 8


def problems(n=300, seed=0):
    """List of dict(truth, taus, P, dP, f0, direction): the Q1 problem set."""
    rng = np.random.default_rng(seed)
    out = []
    for it in range(n):
        taus, P, dP = q1.truth_piece(rng)
        if it % 2 == 1:
            taus, P, dP = taus[::-1].copy(), P[::-1].copy(), dP[::-1].copy()
        f0 = pl.TauBranch(taus, P, dP).field(K)
        d = rng.normal(size=3)
        out.append(dict(truth=it, taus=taus, P=P, dP=dP, f0=f0, direction=d / np.linalg.norm(d)))
    return out


def judge(br, field, residual_tol=1e-8):
    """Sampled check (200 per interval, as Q1) and certified check of one connection."""
    ok_s, g = q1.check(br)
    res = float(np.linalg.norm(br.field(K) - field))
    if np.all(np.isfinite(br.P)) and np.all(np.isfinite(br.dP)):
        c = ce.certify_limits(ce.TauSpans(br), LIM.R_min, LIM.R_max, LIM.kappa_max)["status"]
    else:
        c = "fail"
    return dict(sampled=bool(ok_s and res < residual_tol), certified=bool(c == "pass" and res < residual_tol),
                status=c, kmax=float(g[2]), residual=res)


def table(rows, key, methods=None):
    methods = methods or list(dict.fromkeys(r["method"] for r in rows))
    out = []
    for m in methods:
        for fixed in (True, False):
            g = [r for r in rows if r["method"] == m and r["fixed_end"] == fixed]
            if g:
                out.append(dict(method=m, fixed_end=fixed,
                                ok={str(o): float(np.mean([r[key] for r in g if r["offset"] == o])) for o in OFFSETS},
                                kmax={str(o): float(np.nanmedian([r["kmax"] for r in g if r["offset"] == o])) for o in OFFSETS},
                                ms=float(np.median([r["seconds"] for r in g]) * 1e3),
                                worst_residual=float(max(r["residual"] for r in g))))
    return out


def run_method(name, solve, probs, fixed_options=(True, False)):
    """solve(knots, P0, dP0, field, P1, dP1) -> TauBranch or None."""
    rows = []
    for pr in probs:
        kn = np.linspace(pr["taus"][0], pr["taus"][-1], KNOTS)
        for off in OFFSETS:
            field = pr["f0"] + off * pr["direction"]
            for fixed in fixed_options:
                t0 = time.perf_counter()
                br = solve(kn, pr["P"][0], pr["dP"][0], field, pr["P"][-1] if fixed else None, pr["dP"][-1] if fixed else None)
                dt = time.perf_counter() - t0
                j = judge(br, field) if br is not None else dict(sampled=False, certified=False, status="none", kmax=np.nan, residual=np.inf)
                rows.append(dict(j, truth=pr["truth"], offset=off, fixed_end=fixed, method=name, seconds=dt))
    return rows


def sequential(kn, P0, dP0, field, P1, dP1):
    return steer.connect(kn, P0, dP0, field, P1=P1, dP1=dP1, K=K)[0]


def show(tab, label):
    print(label)
    for s in tab:
        print(f"  {'fixed' if s['fixed_end'] else 'free '} {s['method']:34s} " + " ".join(f"{100 * s['ok'][str(o)]:5.1f}" for o in OFFSETS)
              + "   kmax " + " ".join(f"{s['kmax'][str(o)]:7.1f}" for o in OFFSETS) + f"   {s['ms']:.2f} ms  res<={s['worst_residual']:.0e}")


def main():
    probs = problems()
    rows = run_method("sequential", sequential, probs)
    out = dict(offsets=OFFSETS, knots=KNOTS, sampled=table(rows, "sampled"), certified=table(rows, "certified"), rows=rows,
               disagree=int(sum(r["sampled"] != r["certified"] for r in rows)),
               undecided=int(sum(r["status"] == "undecided" for r in rows)))
    json.dump(out, open(os.path.join(RES, "r0_bench.json"), "w"))
    show(out["sampled"], f"sampled check, % within limits by field offset {OFFSETS}")
    show(out["certified"], "certified check")
    print("sampled and certified disagree on", out["disagree"], "of", len(rows), "; undecided", out["undecided"])


if __name__ == "__main__":
    main()
