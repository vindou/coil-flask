"""N8, iteration 2: robustness of the flat-output search.

(1) Minimum residual against ball radius, two centres, five starts, degree 4.
    With a smooth solution the residual of a degree-d fit falls like a high
    power of the radius; with an obstruction first felt at some order of the
    Taylor expansion it falls like a low power.
(2) Finite-difference check of the identity used in the reduction, on the
    planted example where a, w are known:
        curl(row_c of M) = grad(a_c) x w + a_c curl w,   hence
        [curl rows] w = (w . curl w) a.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import n8_flat_search as n8  # noqa: E402


def scaling(degree=4, radii=(0.4, 0.28, 0.2, 0.14, 0.1), centres=((0.6, 0.3, 1.0), (-0.9, 0.5, 0.4)), starts=5):
    out = []
    for c in centres:
        n8.P0 = np.array(c, float)
        for prob in ("leaf", "full"):
            for h in radii:
                r = n8.solve(prob, degree, h=h, starts=starts)
                out.append(dict(centre=list(c), problem=prob, radius=h, residual=r["rms_minor"], s2_over_s1=r["s2_over_s1"]))
                print(f"centre {c} {prob:5s} radius {h:4.2f}: residual {r['rms_minor']:.2e}, s2/s1 {r['s2_over_s1']:.2e}", flush=True)
            g = [o for o in out if o["centre"] == list(c) and o["problem"] == prob]
            slope = np.polyfit(np.log([o["radius"] for o in g]), np.log([o["residual"] for o in g]), 1)[0]
            print(f"   -> residual ~ radius^{slope:.2f}", flush=True)
            for o in g:
                o["slope"] = float(slope)
    return out


def identity_check(h=0.25, eps=1e-5, n=40, seed=0):
    """Planted example: a*, w* known in closed form (see n8_flat_search.M_planted)."""
    n8.P0 = np.array([0.6, 0.3, 1.0])
    rng = np.random.default_rng(seed)
    x = n8.P0 + 0.5 * h * rng.normal(size=(n, 3))

    def aw(pts):
        u = (pts - n8.P0) / h
        a = np.stack([1 + 0.5 * u[:, 0], 0.7 - 0.3 * u[:, 1] * u[:, 2], 0.4 + 0.2 * u[:, 0] ** 2], axis=1)
        w = np.stack([-0.8 * u[:, 1], 0.8 * u[:, 0], np.ones(len(pts))], axis=1)
        return a, w

    def curl(fn, pts):
        """Curl of a vector field fn(pts) -> (N, 3) by central differences."""
        J = np.zeros((len(pts), 3, 3))            # J[:, i, k] = d f_i / d x_k
        for k in range(3):
            d = np.zeros(3); d[k] = eps
            J[:, :, k] = (fn(pts + d) - fn(pts - d)) / (2 * eps)
        return np.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], axis=1)

    a, w = aw(x)
    cw = curl(lambda p: aw(p)[1], x)
    rows = [curl(lambda p, c=c: n8.M_planted(p, h)[:, c, :], x) for c in range(3)]     # curl of each row
    B = np.stack(rows, axis=1)                                                         # B[:, c, k]
    lhs = np.einsum("pck,pk->pc", B, w)
    rhs = np.sum(w * cw, axis=1)[:, None] * a
    return float(np.abs(lhs - rhs).max() / np.abs(rhs).max()), float(np.abs(np.sum(w * cw, axis=1)).min())


if __name__ == "__main__":
    err, lam = identity_check()
    print(f"identity [curl rows] w = (w . curl w) a on the planted example: relative error {err:.1e} (smallest |w . curl w| {lam:.2f})")
    res = scaling()
    json.dump(dict(identity_error=err, scaling=res), open(os.path.join(os.path.dirname(__file__), "results", "n8b_scaling.json"), "w"))
