"""R2: what limits fixed-end steering.

Part A (reference): for each fixed-end benchmark connection (experiments/
r0_bench.py), a slow general optimiser looks for ANY C^1 cubic curve on 16
knots in the same chart and tau interval that meets the start state, the end
state, the field and the limits.  The linear conditions are removed exactly;
the axial condition and the limits are driven by nonlinear least squares, then
the axial condition is made exact by Newton steps and the result is judged by
the certified check.  Starts: the joint solution, and the reference solution
of the previous (smaller) field offset.  "Not found" is not a proof of
infeasibility.

Part B (structured variants): things that keep "linear conditions plus one
quadratic": more knots, knot placement, smoothness weights, reweighting from
the previous solution, a second chart.

Usage: python3 experiments/r2_limits.py reference [processes] [n]
       python3 experiments/r2_limits.py variants
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import planner as pl  # noqa: E402
from coilflat import steer  # noqa: E402
from coilflat.axial import axial_matrix  # noqa: E402
import r0_bench as rb  # noqa: E402

LIM = rb.LIM
K = rb.K
REF_KNOTS = 16
MARGIN = 0.93


class Reduced:
    """The affine set of (Q, Pv) meeting the linear conditions, in H-orthonormal coordinates."""

    def __init__(self, kn, P0, dP0, field, P1, dP1):
        n = len(kn)
        self.kn, self.n, self.field = kn, n, np.asarray(field, float)
        H = steer.smooth_matrix(kn)
        c = steer.transverse_row(kn)
        self.A = axial_matrix(kn)
        rq, vq = steer._end_rows(n, (P0[0], dP0[0]), (P1[0], dP1[0]))
        rp, vp = steer._end_rows(n, (P0[1], dP0[1]), (P1[1], dP1[1]))
        self.Q0, self.U, _, _ = steer._reduce(H, np.array(rq + [-K * c]), np.array(vq + [field[1]]))
        self.P0, self.V, _, _ = steer._reduce(H, np.array(rp + [K * c]), np.array(vp + [field[0]]))
        self.na = self.U.shape[1]

    def split(self, w):
        return self.Q0 + self.U @ w[:self.na], self.P0 + self.V @ w[self.na:]

    def branch(self, w):
        Q, Pv = self.split(w)
        n = self.n
        return pl.TauBranch(self.kn, np.stack([Q[:n], Pv[:n]], axis=1), np.stack([Q[n:], Pv[n:]], axis=1))

    def axial(self, w):
        Q, Pv = self.split(w)
        return K * Q @ self.A @ Pv - self.field[2]

    def axial_grad(self, w):
        Q, Pv = self.split(w)
        return K * np.concatenate([self.U.T @ (self.A @ Pv), self.V.T @ (self.A.T @ Q)])

    def joint(self):
        Q, Pv = self.split(np.zeros(self.na + self.V.shape[1]))
        M = self.U.T @ self.A @ self.V
        nb = self.V.shape[1]
        S = np.zeros((self.na + nb,) * 2)
        S[:self.na, self.na:] = 0.5 * M
        S[self.na:, :self.na] = 0.5 * M.T
        l = np.concatenate([self.U.T @ (self.A @ Pv), self.V.T @ (self.A.T @ Q)])
        w, _ = steer.min_norm_on_quadric(S, l, self.field[2] / K - Q @ self.A @ Pv)
        return w

    def exact(self, w, iters=6):
        for _ in range(iters):
            r = self.axial(w)
            if abs(r) < 1e-13:
                break
            g = self.axial_grad(w)
            w = w - g * r / (g @ g)
        return w


def geometry(br, per=10):
    with np.errstate(all="ignore"):
        rd = br.wire(br.sample_taus(per), order=2)
        R = np.linalg.norm(rd[:, :, 0], axis=1)
        kap = pl.wire_speed_curvature(rd)[1]
    return R, kap


def residuals(red, w, wscale):
    br = red.branch(w)
    R, kap = geometry(br)
    bad = ~np.isfinite(kap)
    kap = np.where(bad, 1e6, kap)
    R = np.where(np.isfinite(R), R, 1e3)
    return np.concatenate([np.maximum(0.0, kap / (MARGIN * LIM.kappa_max) - 1.0),
                           np.maximum(0.0, LIM.R_min / MARGIN / R - 1.0),
                           np.maximum(0.0, R / (MARGIN * LIM.R_max) - 1.0),
                           [300.0 * red.axial(w)], 1e-4 * w / wscale])


def search(red, w0, max_nfev=250):
    wscale = max(1.0, float(np.linalg.norm(w0)) / np.sqrt(len(w0)))
    try:
        sol = least_squares(lambda w: residuals(red, w, wscale), w0, method="trf", x_scale=wscale, max_nfev=max_nfev, ftol=1e-10, xtol=1e-10)
    except Exception:
        return None, None
    w = red.exact(sol.x)
    br = red.branch(w)
    return w, rb.judge(br, red.field)


def reference_one(pr):
    kn = np.linspace(pr["taus"][0], pr["taus"][-1], REF_KNOTS)
    out, prev = [], None
    for off in rb.OFFSETS:
        field = pr["f0"] + off * pr["direction"]
        red = Reduced(kn, pr["P"][0], pr["dP"][0], field, pr["P"][-1], pr["dP"][-1])
        t0 = time.perf_counter()
        found, how, best_w, kbest = False, None, None, np.inf
        starts = [("joint", red.joint())] + ([("previous offset", prev)] if prev is not None else [])
        for name, w0 in starts:
            j0 = rb.judge(red.branch(w0), field)
            if j0["certified"]:
                found, how, best_w, kbest = True, name + ", as is", w0, j0["kmax"]
                break
            w, j = search(red, w0)
            if j is not None and j["certified"]:
                found, how, best_w, kbest = True, name + ", optimised", w, j["kmax"]
                break
            if j is not None and j["residual"] < 1e-8 and j["kmax"] < kbest:
                best_w, kbest = w, j["kmax"]
        prev = best_w if best_w is not None else prev
        rec = dict(truth=pr["truth"], offset=off, feasible=found, how=how, kmax=float(kbest), seconds=time.perf_counter() - t0)
        if found and pr["truth"] < 16 and off in (0.02, 0.05):
            br = red.branch(best_w)
            rec["points"] = np.round(br.wire(br.sample_taus(8), order=0)[:, :, 0], 4).tolist()
        out.append(rec)
    return out


def run_reference(procs, n):
    import multiprocessing as mp
    probs = rb.problems(n)
    t0 = time.time()
    with mp.Pool(procs) as pool:
        rows = [r for rs in pool.imap(reference_one, probs, chunksize=2) for r in rs]
    path = os.path.join(rb.RES, "r2_reference.json")
    json.dump(dict(n=n, knots=REF_KNOTS, offsets=rb.OFFSETS, rows=rows, wall=time.time() - t0), open(path, "w"))
    for off in rb.OFFSETS:
        g = [r for r in rows if r["offset"] == off]
        hows = {}
        for r in g:
            hows[r["how"]] = hows.get(r["how"], 0) + 1
        print(f"offset {off}: reference finds a certified curve on {sum(r['feasible'] for r in g)} of {len(g)}; {hows}; "
              f"median {np.median([r['seconds'] for r in g]):.2f} s")
    print(f"wall {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ part B

def _knots(kn, n, spacing="uniform"):
    if spacing == "geometric":
        return np.geomspace(kn[0], kn[-1], n)
    return np.linspace(kn[0], kn[-1], n)


def v_joint(n=8, spacing="uniform", power=0.0):
    def solve(kn, P0, dP0, field, P1, dP1):
        return steer.connect_joint(_knots(kn, n, spacing), P0, dP0, field, P1=P1, dP1=dP1, K=K, power=power)[0]
    return solve


def v_reweighted(n=8, rounds=3, peak=0.0, pick="last"):
    def solve(kn, P0, dP0, field, P1, dP1):
        outs = steer.connect_reweighted(_knots(kn, n), P0, dP0, field, P1=P1, dP1=dP1, K=K, rounds=rounds, peak=peak)
        brs = [b for b, i in outs if b is not None and i["ok"]]
        if not brs:
            return None
        if pick == "last":
            return brs[-1]
        # any round within the limits (sampled check inside the search; the judge certifies)
        for b in brs:
            if rb.q1.check(b)[0]:
                return b
        return brs[-1]
    return solve


def chart_variants(pr, field, rng, n_charts=12):
    """The same connection posed in other charts: world end states and field carried over."""
    from coilflat.charts import Chart
    truth = pl.TauBranch(pr["taus"], pr["P"], pr["dP"])
    rd = truth.wire(np.array([pr["taus"][0], pr["taus"][-1]]), order=1)
    sgn = np.sign(pr["taus"][-1] - pr["taus"][0])
    x0, x1 = rd[0, :, 0], rd[1, :, 0]
    t0, t1 = sgn * rd[0, :, 1] / np.linalg.norm(rd[0, :, 1]), sgn * rd[1, :, 1] / np.linalg.norm(rd[1, :, 1])
    mid = x0 / np.linalg.norm(x0) + x1 / np.linalg.norm(x1)
    axes = [mid] + [mid / np.linalg.norm(mid) + 0.6 * rng.normal(size=3) for _ in range(n_charts - 1)]
    out = []
    for ax in axes:
        ch = Chart(ax)
        try:
            r0, r1 = ch.root(x0, t0), ch.root(x1, t1)
        except ValueError:
            continue
        if r0[3] != r1[3] or (r1[0] - r0[0]) * r0[3] <= 0 or min(r0[4], r1[4]) < 0.02:
            continue
        if max(r0[0], r1[0]) / min(r0[0], r1[0]) < 1.05:
            continue
        out.append((ch, r0, r1, ch.field_to_chart(field)))
    return out


def run_charts(probs, solver):
    rng = np.random.default_rng(1)
    rows = []
    for pr in probs:
        for off in rb.OFFSETS:
            field = pr["f0"] + off * pr["direction"]
            t0 = time.perf_counter()
            best = None
            kn = np.linspace(pr["taus"][0], pr["taus"][-1], rb.KNOTS)
            cands = [(None, (kn[0], pr["P"][0], pr["dP"][0]), (kn[-1], pr["P"][-1], pr["dP"][-1]), field)] + chart_variants(pr, field, rng)
            for ch, r0, r1, fc in cands:
                br = solver(np.linspace(r0[0], r1[0], rb.KNOTS), r0[1], r0[2], fc, r1[1], r1[2])
                if br is None:
                    continue
                j = rb.judge(br, fc)
                if best is None or (j["certified"], -j["kmax"]) > (best["certified"], -best["kmax"]):
                    best = dict(j, charts=len(cands), other_chart=ch is not None)
                    if j["certified"] and pr["truth"] < 60:
                        # direct Biot-Savart in world coordinates against the world field, two resolutions
                        f = []
                        for m in (300, 600):
                            pts = br.wire(br.sample_taus(m), order=0)[:, :, 0]
                            pts = pts if ch is None else ch.to_world(pts)
                            f.append(rb.q1.cf.segment_field(pts[:-1], pts[1:], K=K).sum(axis=0))
                        best["bs_error"] = float(np.linalg.norm((4 * f[1] - f[0]) / 3 - field))
                        if pr["truth"] < 16 and off in (0.05, 0.2):
                            best["points"] = np.round(pts[::40], 4).tolist()
                if j["certified"]:
                    break
            rows.append(dict(best, truth=pr["truth"], offset=off, fixed_end=True, seconds=time.perf_counter() - t0))
    return rows


VARIANTS = [
    ("joint, 8 knots", v_joint()),
    ("joint, 16 knots", v_joint(16)),
    ("joint, 8 knots spaced geometrically in tau", v_joint(8, "geometric")),
    ("joint, 8 knots, tau^2 weight", v_joint(8, power=2.0)),
    ("joint, 8 knots, tau^4 weight", v_joint(8, power=4.0)),
    ("joint, 8 knots, tau^-2 weight", v_joint(8, power=-2.0)),
    ("geometric weight, 1 round, 8 knots", v_reweighted(8, 1)),
    ("geometric weight, 3 rounds, 8 knots", v_reweighted(8, 3)),
    ("geometric weight, 3 rounds, 16 knots", v_reweighted(16, 3)),
    ("geometric and peak weight, 6 rounds, 16 knots", v_reweighted(16, 6, peak=1.0)),
    ("geometric and peak weight, any of 6 rounds, 16 knots", v_reweighted(16, 6, peak=1.0, pick="any")),
]


def run_variants(n=300, only=None):
    probs = rb.problems(n)
    rows = []
    for name, solve in VARIANTS:
        if only and only not in name:
            continue
        rs = rb.run_method(name, solve, probs, fixed_options=(True,))
        rows += rs
        rb.show(rb.table(rs, "certified"), "")
    for name, solver in (("joint, 8 knots, best of up to 13 charts", v_joint()),
                         ("geometric and peak weight, any of 6 rounds, 16 knots, best of up to 13 charts", None)):
        if only and only not in name:
            continue
        if solver is None:
            inner = v_reweighted(16, 6, peak=1.0, pick="any")
            solver = lambda kn, P0, dP0, f, P1, dP1: inner(kn, P0, dP0, f, P1, dP1)
        rs = [dict(r, method=name) for r in run_charts(probs, solver)]
        rows += rs
        rb.show(rb.table(rs, "certified"), "")
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "variants":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
        rows = run_variants(n, sys.argv[3] if len(sys.argv) > 3 else None)
        json.dump(dict(n=n, offsets=rb.OFFSETS, certified=rb.table(rows, "certified"), rows=rows), open(os.path.join(rb.RES, "r2_variants.json"), "w"))
    if sys.argv[1] == "reference":
        run_reference(int(sys.argv[2]) if len(sys.argv) > 2 else 8, int(sys.argv[3]) if len(sys.argv) > 3 else 300)
