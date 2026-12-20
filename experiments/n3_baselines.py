"""N3: two baselines on the N2 targets (same loop, junction, limits, budget).

A. Straight-segment propagation.  A tree whose edges are straight segments
   with exact fields, searching all three field components.  Same step mix as
   the tau planner (target field / random field / random point), best of
   several controls per step, restarts, and a final minimum-norm correction
   that makes the field exact.  The bend limit is applied as turn angle per
   unit length between consecutive segments.  The result is a polyline: it has
   a small kink at every vertex.

B. Gradient shape optimisation.  A clamped cubic B-spline leaving the junction
   tangentially; L-BFGS on field mismatch plus penalties for the distance and
   bend limits and a small length term, from several initial shapes, followed
   by the same kind of exact correction.

Both are verified by Biot-Savart: A is a polyline and its segment fields are
exact; B is sampled at two resolutions and extrapolated.

Usage: python3 experiments/n3_baselines.py [A|B] [processes]
Writes experiments/results/n3_<A|B>.json
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402

RES_DIR = os.path.join(os.path.dirname(__file__), "results")
K = 1.0
A_RADIUS = 2.0
THETA0 = np.deg2rad(40.0)
R0 = A_RADIUS * np.array([np.sin(THETA0), 0.0, np.cos(THETA0)])
T0 = np.array([-np.cos(THETA0), 0.0, np.sin(THETA0)])
R_MIN, R_MAX, KAPPA = 0.5, 8.0, 10.0


def poly_field(pts):
    return cf.segment_field(pts[:-1], pts[1:], K=K).sum(axis=0)


def poly_metrics(pts):
    seg = np.diff(pts, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    d = seg / ln[:, None]
    ang = np.arccos(np.clip(np.sum(d[:-1] * d[1:], axis=1), -1, 1))
    kap = ang / (0.5 * (ln[:-1] + ln[1:])) if len(ang) else np.zeros(0)
    # closest approach of each segment to A
    t = np.clip(-np.sum(pts[:-1] * seg, axis=1) / ln ** 2, 0, 1)
    rmin = np.linalg.norm(pts[:-1] + t[:, None] * seg, axis=1).min()
    return ln.sum(), (kap.max() if len(kap) else 0.0), rmin, np.linalg.norm(pts, axis=1).max()


def modes(n, n_modes=4, skip=2):
    """Smooth displacement profiles over vertices; the first `skip` vertices
    stay fixed so the junction and its tangent are untouched."""
    u = np.clip((np.arange(n) - (skip - 1)) / max(n - skip, 1), 0, 1)
    env = np.sin(0.5 * np.pi * u) ** 2
    return np.array([env * np.cos(k * np.pi * u) for k in range(n_modes)])


def polish(pts, target, n_modes=4, iters=12, tol=1e-10, max_shift=0.6):
    """Minimum-norm vertex displacement over smooth modes making the field exact."""
    g = modes(len(pts), n_modes)
    coef = np.zeros((n_modes, 3))
    for _ in range(iters):
        cur = pts + g.T @ coef
        f = poly_field(cur)
        res = target - f
        if not np.all(np.isfinite(f)):
            return None
        if np.linalg.norm(res) < tol:
            return cur
        J = np.zeros((3, 3 * n_modes))
        h = 1e-6
        for j in range(3 * n_modes):
            d = np.zeros(3 * n_modes)
            d[j] = h
            J[:, j] = (poly_field(pts + g.T @ (coef + d.reshape(n_modes, 3))) - f) / h
        coef = coef + (np.linalg.pinv(J) @ res).reshape(n_modes, 3)
        if np.abs(coef).max() > max_shift:
            return None
    return None


def limits_ok(pts, kappa=KAPPA, rmin=R_MIN):
    L, kmax, rm, rM = poly_metrics(pts)
    return kmax <= kappa and rm >= rmin and rM <= R_MAX


# ------------------------------------------------------------ baseline A

def segment_tree(target, rng, max_nodes=1500, time_limit=20.0, n_controls=6,
                 greedy=0.3, field_rrt=0.4, top_k=8, attempt_radius=0.15,
                 margin_R=1.3, margin_kappa=0.5, close_after=3, max_attempts=300, seg_len=(0.1, 0.3)):
    t0 = time.perf_counter()
    grow_k, grow_r = KAPPA * margin_kappa, R_MIN * margin_R
    pos = [R0, R0 + 0.1 * T0]                 # first segment along the loop's tangent
    dirs = [T0, T0]
    parent = [-1, 0]
    field = [np.zeros(3), poly_field(np.array(pos))]
    length = [0.0, 0.1]
    fails = [close_after, 0]
    st = dict(nodes=2, edges_tried=0, edges_valid=0, attempts=0, best_field_distance=np.inf)

    def branch(i):
        idx = []
        while i >= 0:
            idx.append(i)
            i = parent[i]
        return np.array([pos[j] for j in idx[::-1]])

    def children(a):
        out = []
        for _ in range(n_controls):
            ln = rng.uniform(*seg_len)
            ang = rng.uniform(0, grow_k * ln) * rng.random()
            perp = rng.normal(size=3)
            perp -= perp.dot(dirs[a]) * dirs[a]
            perp /= np.linalg.norm(perp)
            d = np.cos(ang) * dirs[a] + np.sin(ang) * perp
            p1 = pos[a] + ln * d
            st["edges_tried"] += 1
            seg = p1 - pos[a]
            t = np.clip(-pos[a].dot(seg) / ln ** 2, 0, 1)
            if np.linalg.norm(pos[a] + t * seg) < grow_r or np.linalg.norm(p1) > R_MAX:
                continue
            st["edges_valid"] += 1
            f = field[a] + cf.segment_field(pos[a][None, :], p1[None, :], K=K)[0]
            out.append((p1, d, f, length[a] + ln))
        return out

    while st["nodes"] < max_nodes and time.perf_counter() - t0 < time_limit:
        open_idx = np.where(np.array(fails) < close_after)[0]
        if len(open_idx) == 0:
            break
        u = rng.random()
        F = np.array(field)[open_idx]
        if u < greedy:
            aim = target
            a = int(open_idx[rng.choice(np.argsort(np.linalg.norm(F - aim, axis=1))[:top_k])])
            key = lambda c: np.linalg.norm(c[2] - aim)  # noqa: E731
        elif u < greedy + field_rrt:
            allF = np.array(field)
            lo, hi = np.minimum(allF.min(axis=0), target), np.maximum(allF.max(axis=0), target)
            pad = 0.2 * (hi - lo) + 0.05
            aim = rng.uniform(lo - pad, hi + pad)
            a = int(open_idx[np.argmin(np.linalg.norm(F - aim, axis=1))])
            key = lambda c: np.linalg.norm(c[2] - aim)  # noqa: E731
        else:
            x = rng.normal(size=3)
            x *= rng.uniform(R_MIN, 3.0) / np.linalg.norm(x)
            a = int(open_idx[np.argmin(np.linalg.norm(np.array(pos)[open_idx] - x, axis=1))])
            key = lambda c: np.linalg.norm(c[0] - x)  # noqa: E731
        ch = children(a)
        if not ch:
            fails[a] += 1
            continue
        p1, d, f, L = min(ch, key=key)
        pos.append(p1); dirs.append(d); parent.append(a); field.append(f); length.append(L); fails.append(0)
        i = len(pos) - 1
        st["nodes"] = i + 1
        fd = float(np.linalg.norm(f - target))
        st["best_field_distance"] = min(st["best_field_distance"], fd)
        if fd < attempt_radius and st["attempts"] < max_attempts:
            st["attempts"] += 1
            out = polish(branch(i), target)
            if out is not None and limits_ok(out):
                st["seconds"] = time.perf_counter() - t0
                return out, st
    st["seconds"] = time.perf_counter() - t0
    return None, st


def run_A(args):
    idx, target, budget = args[:3]
    target = np.asarray(target)
    rng = np.random.default_rng(5000 + idx)
    t0 = time.perf_counter()
    tot = dict(trees=0, nodes=0, attempts=0, best_field_distance=np.inf)
    pts = None
    while time.perf_counter() - t0 < budget:
        pts, st = segment_tree(target, rng, time_limit=budget - (time.perf_counter() - t0))
        tot["trees"] += 1
        tot["nodes"] += st["nodes"]
        tot["attempts"] += st["attempts"]
        tot["best_field_distance"] = min(tot["best_field_distance"], st["best_field_distance"])
        if pts is not None:
            break
    rec = dict(idx=idx, target=target.tolist(), solved=pts is not None, seconds=time.perf_counter() - t0, **tot)
    if pts is not None:
        L, kmax, rm, rM = poly_metrics(pts)
        rec.update(length=L, max_curvature=float(kmax), R_min=float(rm), R_max=float(rM),
                   error=float(np.linalg.norm(poly_field(pts) - target)), vertices=len(pts),
                   length_bound=float(rm ** 2 * np.linalg.norm(target) / K))
        if len(args) > 3 and args[3]:
            rec["points"] = pts.tolist()
    return rec


# ------------------------------------------------------------ baseline B

def bspline_matrix(n_ctrl, n_samp):
    """Sampling matrix of a clamped uniform cubic B-spline."""
    from scipy.interpolate import BSpline
    k = 3
    knots = np.concatenate([np.zeros(k), np.linspace(0, 1, n_ctrl - k + 1), np.ones(k)])
    u = np.linspace(0, 1, n_samp)
    M = np.zeros((n_samp, n_ctrl))
    for j in range(n_ctrl):
        c = np.zeros(n_ctrl)
        c[j] = 1.0
        M[:, j] = BSpline(knots, c, k)(u)
    return M


_BS = {}


def spline_points(free, lam, n_samp):
    """Control points: c0 = junction, c1 = junction + lam * tangent, rest free."""
    n_ctrl = 2 + len(free) // 3
    key = (n_ctrl, n_samp)
    if key not in _BS:
        _BS[key] = bspline_matrix(n_ctrl, n_samp)
    ctrl = np.vstack([R0, R0 + lam * T0, free.reshape(-1, 3)])
    return _BS[key] @ ctrl


def objective(x, target, n_samp=120, w_len=1e-3, w_pen=1.0):
    lam, free = abs(x[0]) + 0.05, x[1:]
    pts = spline_points(free, lam, n_samp)
    f = poly_field(pts)
    seg = np.diff(pts, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    d = seg / ln[:, None]
    cosang = np.clip(np.sum(d[:-1] * d[1:], axis=1), -1, 1)
    kap = np.sqrt(np.maximum(2 - 2 * cosang, 0)) / (0.5 * (ln[:-1] + ln[1:]))
    R = np.linalg.norm(pts, axis=1)
    pen = (np.sum(np.maximum(kap - 0.5 * KAPPA, 0) ** 2) / len(kap)
           + np.sum(np.maximum(1.3 * R_MIN - R, 0) ** 2) * 10 / len(R))
    return float(np.sum((f - target) ** 2) + w_len * ln.sum() + w_pen * pen)


def run_B(args):
    from scipy.optimize import minimize
    idx, target, budget = args[:3]
    target = np.asarray(target)
    rng = np.random.default_rng(7000 + idx)
    t0 = time.perf_counter()
    starts = 0
    best = None
    evals = 0
    while time.perf_counter() - t0 < budget:
        starts += 1
        n_free = int(rng.integers(5, 9))
        # initial shape: continue along the tangent, then drift with random curvature
        p, d = R0 + 0.3 * T0, T0.copy()
        free = []
        for _ in range(n_free):
            d = d + 0.6 * rng.normal(size=3)
            d /= np.linalg.norm(d)
            p = p + rng.uniform(0.25, 0.6) * d
            if np.linalg.norm(p) < 0.8:
                p *= 0.8 / np.linalg.norm(p)
            free.append(p)
        x0 = np.concatenate([[0.3], np.array(free).ravel()])
        left = budget - (time.perf_counter() - t0)
        res = minimize(objective, x0, args=(target,), method="L-BFGS-B",
                       options=dict(maxiter=150, maxfun=int(min(6000, max(200, left * 400)))))
        evals += res.nfev
        pts = spline_points(res.x[1:], abs(res.x[0]) + 0.05, 400)
        f = poly_field(pts)
        if np.linalg.norm(f - target) < 0.15:
            out = polish(pts, target)
            if out is not None and limits_ok(out):
                best = out
                break
    rec = dict(idx=idx, target=target.tolist(), solved=best is not None,
               seconds=time.perf_counter() - t0, starts=starts, evals=evals)
    if best is not None:
        L, kmax, rm, rM = poly_metrics(best)
        rec.update(length=L, max_curvature=float(kmax), R_min=float(rm), R_max=float(rM),
                   error=float(np.linalg.norm(poly_field(best) - target)), vertices=len(best),
                   length_bound=float(rm ** 2 * np.linalg.norm(target) / K))
        if len(args) > 3 and args[3]:
            rec["points"] = best.tolist()
    return rec


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    n2 = json.load(open(os.path.join(RES_DIR, "n2_reach.json")))
    budget = n2["budget"]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else len(n2["records"])
    jobs = [(r["idx"], r["target"], budget) for r in n2["records"][:limit]]
    fn = run_A if which == "A" else run_B
    t0 = time.perf_counter()
    if procs > 1:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            recs = pool.map(fn, jobs, chunksize=1)
    else:
        recs = [fn(j) for j in jobs]
    with open(os.path.join(RES_DIR, f"n3_{which}.json"), "w") as fh:
        json.dump(dict(budget=budget, records=recs), fh)
    s = [r for r in recs if r["solved"]]
    print(f"baseline {which}: solved {len(s)}/{len(recs)}, wall {time.perf_counter() - t0:.0f} s")
    if s:
        print(f"  time median {np.median([r['seconds'] for r in s]):.1f} s; "
              f"length/bound median {np.median([r['length'] / r['length_bound'] for r in s]):.1f}; "
              f"max curvature median {np.median([r['max_curvature'] for r in s]):.1f}; "
              f"worst field error {max(r['error'] for r in s):.1e}")


if __name__ == "__main__":
    main()
