"""Q3: a length-optimised gradient baseline.

The gradient spline method gets the shortening procedure P7 gave the chained
planner, in its own representation.  The wire is a clamped cubic B-spline in
world coordinates leaving the junction tangentially; the unknowns are its
control points.  Each round runs a few Levenberg-Marquardt iterations on
[field conditions, limit penalties, length], then restores the field exactly
without the length term; a round is kept only if the wire is shorter and still
passes the common requirements (fair_check).  Same weights, same round
structure, same 40 s cap as coilflat.multishoot.shorten.

Both methods are run on the 120 targets: plan (20 s), then shorten (40 s).
  gradient: experiments/p3_fair.run_gradient, then shorten_spline
  chained:  planner with steering edges (Q2), then multishoot.shorten

Usage: python3 experiments/q3_length.py [processes] [gradient|chained|arcs|all] [limit]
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
from coilflat import chain as cn  # noqa: E402
from coilflat import multishoot as ms  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.fair import fair_check  # noqa: E402
import m6_gluing as m6  # noqa: E402
import n3_baselines as n3  # noqa: E402
import p1_chain as p1  # noqa: E402
import p3_fair as p3  # noqa: E402
import p4_clearance as p4  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
K = 1.0
SHORTEN_SECONDS = float(os.environ.get("Q3_SHORTEN_SECONDS", 40.0))
N_SAMP = 400
# Q3_STRONG=1: the gradient method alone gets more rounds and a much tighter stopping rule (in its favour)
STRONG = dict(rounds=60, min_gain=1e-5, floor=4096.0) if os.environ.get("Q3_STRONG") else {}
SOFT = dict(kappa=8.0, R_min=0.6, R_max=7.2)       # the same soft limits as multishoot.soft_limits


def curve(x, n=N_SAMP):
    return n3.spline_points(x[1:], abs(x[0]) + 0.05, n)


def field(x):
    """Field of the spline: polylines at n and 2n samples, extrapolated."""
    return (4.0 * n3.poly_field(curve(x, 2 * N_SAMP)) - n3.poly_field(curve(x, N_SAMP))) / 3.0


def geometry(pts):
    seg = np.diff(pts, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    d = seg / ln[:, None]
    ang = np.arccos(np.clip(np.sum(d[:-1] * d[1:], axis=1), -1, 1))
    return ln.sum(), ang / (0.5 * (ln[:-1] + ln[1:])), np.linalg.norm(pts, axis=1)


def fit_spline(points, n_ctrl):
    """Least-squares clamped cubic B-spline through `points`, first control point at the junction,
    second along the junction tangent."""
    pts = np.asarray(points, float)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    u = np.linspace(0, arc[-1], 300)
    P = np.stack([np.interp(u, arc, pts[:, k]) for k in range(3)], axis=1)
    M = n3.bspline_matrix(n_ctrl, 300)
    # unknowns: lam, then free control points (n_ctrl - 2) x 3
    A = np.zeros((900, 1 + 3 * (n_ctrl - 2)))
    b = (P - (M[:, :1] + M[:, 1:2]) * n3.R0[None, :]).ravel()
    A[:, 0] = (M[:, 1:2] * n3.T0[None, :]).ravel()
    for j in range(n_ctrl - 2):
        for k in range(3):
            A[k::3, 1 + 3 * j + k] = M[:, 2 + j]
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    sol[0] = max(sol[0], 0.06) - 0.05
    return sol


TERMINAL = None      # optional: x -> residual vector of end conditions (set by experiments/r4_lead.py)


def _residual(x, target, wL, weight=30.0, extra=None):
    pts = curve(x)
    L, kap, R = geometry(pts)
    c = target - field(x)
    if extra is not None:                     # field of whatever follows the wire (Q4: the lead's bend)
        c = c - extra(x)
    if TERMINAL is not None:                  # R4: conditions on the wire's end, exact like the field
        c = np.concatenate([c, TERMINAL(x)])
    pen = np.concatenate([np.maximum(0.0, kap - SOFT["kappa"]) / SOFT["kappa"], np.maximum(0.0, SOFT["R_min"] - R),
                          np.maximum(0.0, R - SOFT["R_max"])])
    parts = [weight * c, pen] + ([np.array([wL * L])] if wL > 0 else [])
    return np.concatenate(parts), c, L


def _lm(x, target, wL, iters, tol, t_end, extra=None):
    """Levenberg-Marquardt, numerical Jacobian.  With wL = 0 stops when the field is exact and no penalty is active."""
    r, c, L = _residual(x, target, wL, extra=extra)
    mu, h = 1e-2, 1e-6
    for _ in range(iters):
        if wL == 0 and np.linalg.norm(c) < tol:
            return x, True
        if time.time() > t_end:
            break
        J = np.zeros((r.size, x.size))
        for j in range(x.size):
            q = x.copy()
            q[j] += h
            J[:, j] = (_residual(q, target, wL, extra=extra)[0] - r) / h
        g, H = J.T @ r, J.T @ J
        d = np.maximum(np.diag(H), 1e-12)
        while True:
            xn = x - np.linalg.solve(H + mu * np.diag(d), g)
            r2, c2, L2 = _residual(xn, target, wL, extra=extra)
            if np.all(np.isfinite(r2)) and np.linalg.norm(r2) < np.linalg.norm(r):
                x, r, c, L = xn, r2, c2, L2
                mu = max(mu / 4.0, 1e-12)
                break
            mu *= 4.0
            if mu > 1e12:
                return x, bool(wL == 0 and np.linalg.norm(c) < tol)
    return x, bool(wL == 0 and np.linalg.norm(c) < tol)


def shorten_spline(points, target, accept, length_weight=1.0, rounds=12, stage_iters=6, time_limit=40.0,
                   min_gain=1e-3, floor=16.0, info=None):
    """The gradient method's wire, shortened with field and requirements kept.  Returns control
    parameters x (use curve(x)) or None if the design cannot be reproduced as a spline that passes."""
    info = {} if info is None else info
    t_end = time.time() + time_limit
    target = np.asarray(target, float)
    x = None
    for n_ctrl in (10, 14, 20, 28):
        x0, ok = _lm(fit_spline(points, n_ctrl), target, 0.0, 60, 1e-10, t_end)
        if ok and accept(curve(x0)):
            x = x0
            info["n_ctrl"] = n_ctrl
            break
    if x is None:
        info["why"] = "start"
        return None
    best, best_L = x.copy(), geometry(curve(x))[0]
    info.update(length_start=best_L, kept=0, rejected=0)
    w0 = length_weight * ms.REF_LENGTH / best_L
    w = w0
    for _ in range(rounds):
        if time.time() > t_end:
            break
        x1, _ = _lm(best.copy(), target, w, stage_iters, 1e-10, t_end)
        x2, ok = _lm(x1, target, 0.0, 60, 1e-10, t_end + 2.0)
        L2 = geometry(curve(x2))[0]
        if ok and L2 < best_L and accept(curve(x2)):
            gain = best_L - L2
            best, best_L = x2.copy(), L2
            info["kept"] += 1
            if gain < min_gain * best_L:
                break
        else:
            info["rejected"] += 1
            w *= 0.5
            if w < w0 / floor:
                break
    info.update(length_end=best_L, why="done")
    return best


def verify_spline(x, target):
    f = [n3.poly_field(curve(x, n)) for n in (800, 1600)]
    pts = curve(x, 1600)
    L, kap, R = geometry(pts)
    return dict(length=float(L), max_curvature=float(kap.max()), R_min=float(R.min()), R_max=float(R.max()),
                error_2n=float(np.linalg.norm(f[1] - target)), error_extrap=float(np.linalg.norm((4 * f[1] - f[0]) / 3 - target)),
                fair=bool(fair_check(curve(x, 400))[0]))


def _accept_points(pts):
    return fair_check(pts)[0]


def gradient_one(args):
    idx, target, budget = args
    target = np.asarray(target, float)
    r = p3.run_gradient((idx, list(target), budget))
    rec = dict(idx=idx, target=target.tolist(), solved=r["solved"], seconds_plan=r["seconds"])
    if not r["solved"]:
        return rec
    info = {}
    t1 = time.perf_counter()
    x = shorten_spline(np.array(r["points"]), target, _accept_points, time_limit=SHORTEN_SECONDS, info=info, **STRONG)
    rec.update(before=dict(length=r["length"], max_curvature=r["max_curvature"]), seconds_shorten=time.perf_counter() - t1,
               shortened=x is not None, why=info.get("why"), n_ctrl=info.get("n_ctrl"), rounds_kept=info.get("kept"),
               rounds_rejected=info.get("rejected"), length_start=info.get("length_start"), points_before=r["points"][::3])
    if x is not None:
        rec["after"] = verify_spline(x, target)
        rec["points"] = np.round(curve(x, 150), 4).tolist()
    return rec


def chained_one(args):
    idx, target, budget = args
    target = np.asarray(target, float)

    def accept(pieces):
        return fair_check(cn.chain_points(pieces, per_interval=60))[0]

    par = cn.ChainParams(accept=accept, clearance=p4.make_clearance(), steer=True)
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=budget, par=par)
    rec = dict(idx=idx, target=target.tolist(), solved=pieces is not None, seconds_plan=float(st["seconds"]))
    if pieces is None:
        return rec
    v0 = p1.verify(pieces, target)
    info = {}
    t1 = time.perf_counter()
    sp = ms.shorten(pieces, target, pl.Limits(), K=K, accept=accept, length_weight=1.0, time_limit=SHORTEN_SECONDS, info=info)
    rec.update(before=dict(length=v0["length"], max_curvature=v0["max_curvature"]), seconds_shorten=time.perf_counter() - t1,
               shortened=sp is not None, why=info.get("why"), rounds_kept=info.get("kept"), rounds_rejected=info.get("rejected"),
               n_pieces=len(pieces))
    if sp is not None:
        v = p1.verify(sp, target)
        rec["after"] = dict(length=v["length"], max_curvature=v["max_curvature"], R_min=v["R_min"], R_max=v["R_max"],
                            error_2n=v["error_2n"], error_extrap=v["error_extrap"],
                            fair=bool(fair_check(cn.chain_points(sp, per_interval=60))[0]))
        rec["geometry"] = p1.geometry(sp)
    return rec


def arc_one(args):
    ang, seed = args
    target = np.array([0.0, -K * ang / m6.A_RADIUS, 0.0])
    r = p3.run_gradient((seed, list(target), 20.0))
    rec = dict(angle=ang, seed=seed, solved=r["solved"], arc_length=m6.A_RADIUS * ang)
    if r["solved"]:
        info = {}
        x = shorten_spline(np.array(r["points"]), target, _accept_points, time_limit=SHORTEN_SECONDS, info=info)
        rec.update(before=r["length"], shortened=x is not None, why=info.get("why"))
        if x is not None:
            rec["after"] = verify_spline(x, target)
            rec["points"] = np.round(curve(x, 100), 4).tolist()
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    jobs = [(r["idx"], r["target"], n2["budget"]) for r in n2["records"][:limit]]
    path = os.path.join(RES, "q3_length.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    out["shorten_seconds"] = SHORTEN_SECONDS
    from multiprocessing import Pool
    with Pool(procs) as pool:
        for name, fn in (("gradient", gradient_one), ("chained", chained_one), ("gradient_strong", gradient_one)):
            if part in (name, "all") and (name != "gradient_strong" or STRONG) and (name != "gradient" or not STRONG):
                out[name] = pool.map(fn, jobs, chunksize=1)
                json.dump(out, open(path, "w"))
                s = [r for r in out[name] if r.get("shortened")]
                print(f"{name}: planned {sum(r['solved'] for r in out[name])}, shortened {len(s)}; length median "
                      f"{np.median([r['before']['length'] for r in s]):.2f} -> {np.median([r['after']['length'] for r in s]):.2f}; "
                      f"still fair {sum(r['after']['fair'] for r in s)}; worst field error {max(r['after']['error_extrap'] for r in s):.1e}", flush=True)
        if part in ("arcs", "all"):
            out["arcs"] = pool.map(arc_one, [(a, s) for a in (0.2, 0.4) for s in range(4)][:limit], chunksize=1)
            json.dump(out, open(path, "w"))
            for r in out["arcs"]:
                print(f"arc {r['angle']} seed {r['seed']}: " + (f"{r['before']:.3f} -> {r['after']['length']:.3f} (arc {r['arc_length']:.3f})"
                                                              if r.get("shortened") else f"solved {r['solved']}, why {r.get('why')}"))


if __name__ == "__main__":
    main()
