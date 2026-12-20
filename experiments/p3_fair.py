"""P3: all three methods under the same requirements.

Every method must return a smooth wire whose dense world-space sampling passes
coilflat.fair.fair_check: distance bounds, bend limit as curvature of the
smooth wire, and clearance 0.10 to itself, to the loop and for the radial
lead.  A method keeps searching within the 20 s budget when a design fails.

  chain     the chained planner, with fair_check as its acceptance test
  segments  the straight-segment tree; each candidate polyline is replaced by
            a C^1 cubic through its vertices, its field re-corrected, then checked
  gradient  the gradient spline optimisation; its (already smooth) result is checked

Usage: python3 experiments/p3_fair.py [processes] [n_targets] [methods, e.g. chain,segments,gradient]
"""
import functools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import chain as cn  # noqa: E402
from coilflat.fair import fair_check, smooth_through  # noqa: E402
import n3_baselines as n3  # noqa: E402
import p1_chain as p1  # noqa: E402
import m6_gluing as m6  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
_orig_polish = n3.polish
_orig_tree = n3.segment_tree
# The segment tree grows with turn angle per unit length up to SEG_MARGIN * bend limit.  A smooth
# curve through such a polyline has about 2.4 times that curvature, so the 0.5 used in N3 gives
# smooth wires over the limit (median 12); 0.3 leaves room.
SEG_MARGIN = float(os.environ.get("SEG_MARGIN", "0.3"))
# Equal segment lengths: with lengths between 0.1 and 0.3 a turn allowed by the average of two
# adjacent lengths has to be made within the short one by a smooth wire.
SEG_LEN = float(os.environ.get("SEG_LEN", "0.2"))
REASONS = {}


def _count(reason):
    REASONS[reason] = REASONS.get(reason, 0) + 1


def _fair_limits(pts, **_):
    ok, why = fair_check(pts)
    _count(why or "ok")
    return ok


def _smooth_polish(vertices, target, iters=10, tol=1e-10, max_turn=1.0, **kw):
    """The segment tree's finaliser under the smooth-wire requirement.

    The wire is the C^1 cubic through the vertices.  Its field is made exact by
    a minimum-norm change of the DIRECTION of every segment after the first
    (two angles each), with vertices rebuilt by summing the segments, so a
    change is carried along the rest of the wire: the analogue of the chained
    planner's shooting on controls.  Gauss-Newton, numerical Jacobian.

    Two weaker finalisers were tried first and are recorded in PROGRESS.md P3:
    the smooth displacement modes of N3, and independent displacement of every
    vertex.  Both drove the smooth wire's curvature to 30-120."""
    v0 = np.asarray(vertices, float)
    seg = np.diff(v0, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    d0 = seg / ln[:, None]
    n = len(ln)
    if n < 3:
        return None
    e1 = np.cross(d0, [0.0, 0.0, 1.0])
    bad = np.linalg.norm(e1, axis=1) < 0.2
    e1[bad] = np.cross(d0[bad], [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(d0, e1)
    x = np.zeros(2 * (n - 1))
    h = 1e-6

    def curve(xx):
        ab = xx.reshape(-1, 2)
        d = d0.copy()
        d[1:] = d0[1:] + ab[:, :1] * e1[1:] + ab[:, 1:] * e2[1:]
        d /= np.linalg.norm(d, axis=1)[:, None]
        v = np.vstack([v0[:1], v0[0] + np.cumsum(ln[:, None] * d, axis=0)])
        return smooth_through(v, m6.LOOP_TANGENT)

    for _ in range(iters):
        dense = curve(x)
        f = n3.poly_field(dense)
        if not np.all(np.isfinite(f)):
            return None
        res = target - f
        if np.linalg.norm(res) < tol:
            return dense
        J = np.zeros((3, x.size))
        for j in range(x.size):
            q = x.copy()
            q[j] += h
            J[:, j] = (n3.poly_field(curve(q)) - f) / h
        x = x + np.linalg.pinv(J) @ res
        if np.abs(x).max() > max_turn:
            return None
    return None


def metrics(pts, target):
    seg = np.diff(pts, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    d = seg / ln[:, None]
    ang = np.arccos(np.clip(np.sum(d[:-1] * d[1:], axis=1), -1, 1))
    f = cf.segment_field(pts[:-1], pts[1:]).sum(axis=0)
    return dict(length=float(ln.sum()), max_curvature=float(np.max(ang / (0.5 * (ln[:-1] + ln[1:])))),
                R_min=float(np.linalg.norm(pts, axis=1).min()), R_max=float(np.linalg.norm(pts, axis=1).max()),
                polyline_field_error=float(np.linalg.norm(f - target)))


def run_segments(args):
    idx, target, budget = args
    REASONS.clear()
    n3.polish, n3.limits_ok = _smooth_polish, _fair_limits
    n3.segment_tree = functools.partial(_orig_tree, margin_kappa=SEG_MARGIN, seg_len=(SEG_LEN, SEG_LEN))
    r = n3.run_A((idx, target, budget, True))
    rec = dict(idx=idx, target=list(target), solved=r["solved"], seconds=r["seconds"], reasons=dict(REASONS))
    if r["solved"]:
        pts = np.array(r["points"])
        rec.update(metrics(pts, np.asarray(target)))
        rec["points"] = np.round(pts[:: max(1, len(pts) // 150)], 4).tolist()
    return rec


def run_gradient(args):
    idx, target, budget = args
    REASONS.clear()
    n3.polish, n3.limits_ok = _orig_polish, _fair_limits
    r = n3.run_B((idx, target, budget, True))
    rec = dict(idx=idx, target=list(target), solved=r["solved"], seconds=r["seconds"], reasons=dict(REASONS))
    if r["solved"]:
        pts = np.array(r["points"])
        rec.update(metrics(pts, np.asarray(target)))
        rec["points"] = np.round(pts[:: max(1, len(pts) // 150)], 4).tolist()
    return rec


def run_chain(args):
    idx, target, budget = args
    REASONS.clear()

    def accept(pieces):
        ok, why = fair_check(cn.chain_points(pieces, per_interval=60))
        _count(why or "ok")
        return ok

    target = np.asarray(target, float)
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=budget, par=cn.ChainParams(accept=accept))
    rec = dict(idx=idx, target=target.tolist(), solved=pieces is not None, seconds=float(st["seconds"]), reasons=dict(REASONS),
               attempts=st["attempts"])
    if pieces is not None:
        v = p1.verify(pieces, target)
        pts = cn.chain_points(pieces, per_interval=60)
        rec.update(metrics(pts, target))
        rec.update(length=v["length"], error_2n=v["error_2n"], error_extrap=v["error_extrap"], n_pieces=len(pieces),
                   analytic_max_curvature=v["max_curvature"], geometry=p1.geometry(pieces))
    return rec


RUN = dict(chain=run_chain, segments=run_segments, gradient=run_gradient)


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(n2["records"])
    methods = sys.argv[3].split(",") if len(sys.argv) > 3 else ["chain", "segments", "gradient"]
    from multiprocessing import Pool
    for name in methods:
        jobs = [(r["idx"], r["target"], n2["budget"]) for r in n2["records"][:limit]]
        t0 = time.perf_counter()
        with Pool(procs) as pool:
            recs = pool.map(RUN[name], jobs, chunksize=1)
        json.dump(dict(budget=n2["budget"], records=recs), open(os.path.join(RES, f"p3_{name}.json"), "w"))
        s = [r for r in recs if r["solved"]]
        why = {}
        for r in recs:
            for k, v in r["reasons"].items():
                why[k] = why.get(k, 0) + v
        print(f"{name}: solved {len(s)}/{len(recs)}; wall {time.perf_counter() - t0:.0f} s")
        if s:
            print(f"  time median {np.median([r['seconds'] for r in s]):.2f} s; length median {np.median([r['length'] for r in s]):.2f}; "
                  f"max curvature median {np.median([r['max_curvature'] for r in s]):.1f}, max {max(r['max_curvature'] for r in s):.2f}; "
                  f"R_min min {min(r['R_min'] for r in s):.2f}; worst polyline field error {max(r['polyline_field_error'] for r in s):.1e}")
        print(f"  outcomes of the fair check over all candidates: {why}")


if __name__ == "__main__":
    main()
