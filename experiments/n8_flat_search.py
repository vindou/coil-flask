"""N8: is there a fully flat output y = b - Psi(r) with one-derivative recovery?

Such an output exists exactly when there is a map Psi: R^3 -> R^3 with

    rank( M(rho) - D Psi(rho) ) <= 1      everywhere near some point,

where M u = K rho x u / R^3 (so b' = M rho').  Then y' = (M - D Psi) rho' moves
along a single direction a(rho), and the wire position follows from y and y'.
PROGRESS.md M3 ruled out the case where the kernel plane field is integrable.

This script looks for Psi numerically: Psi is a polynomial of total degree d in
local coordinates on a small ball, and the sum of squared 2x2 minors of
M - D Psi over collocation points is minimised (Levenberg-Marquardt, analytic
Jacobian).  If a smooth solution exists the residual falls rapidly with d; if
there is an obstruction it stalls.

Three problems, same code:
  full      all three rows of M                      (the open question)
  leaf      only the x and y rows                    (a solution is known: the leaf output)
  planted   M replaced by D Psi* + a* w*^T with a non-integrable w*
            (a solution exists by construction; tests that the search can
            find solutions of exactly the kind in question)
"""
import itertools
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

K = 1.0
P0 = np.array([0.6, 0.3, 1.0])


def M_true(x):
    """M[p, c, k]: b_c' = sum_k M[c, k] rho_k'."""
    R3 = np.linalg.norm(x, axis=1) ** 3
    M = np.zeros((len(x), 3, 3))
    M[:, 0, 1], M[:, 0, 2] = -x[:, 2], x[:, 1]
    M[:, 1, 0], M[:, 1, 2] = x[:, 2], -x[:, 0]
    M[:, 2, 0], M[:, 2, 1] = -x[:, 1], x[:, 0]
    return K * M / R3[:, None, None]


def M_planted(x, h):
    """D Psi* + a* w*^T with w* = (-y, x, 1)-like (contact, non-integrable) in local coordinates."""
    u = (x - P0) / h
    # Psi* = (sin u0 + u1 u2, u0^2 - u2, cos u1 + u0 u2)
    D = np.zeros((len(x), 3, 3))
    D[:, 0, 0], D[:, 0, 1], D[:, 0, 2] = np.cos(u[:, 0]), u[:, 2], u[:, 1]
    D[:, 1, 0], D[:, 1, 2] = 2 * u[:, 0], -1.0
    D[:, 2, 0], D[:, 2, 1], D[:, 2, 2] = u[:, 2], -np.sin(u[:, 1]), u[:, 0]
    D /= h
    a = np.stack([1 + 0.5 * u[:, 0], 0.7 - 0.3 * u[:, 1] * u[:, 2], 0.4 + 0.2 * u[:, 0] ** 2], axis=1)
    w = np.stack([-0.8 * u[:, 1], 0.8 * u[:, 0], np.ones(len(x))], axis=1)   # w . curl w != 0
    return D + a[:, :, None] * w[:, None, :]


def basis_grad(x, h, d):
    """Gradients of the monomials of total degree 1..d in u = (x - P0)/h: (points, n_basis, 3)."""
    u = (x - P0) / h
    exps = [e for e in itertools.product(range(d + 1), repeat=3) if 1 <= sum(e) <= d]
    G = np.zeros((len(x), len(exps), 3))
    for j, (a, b, c) in enumerate(exps):
        for k, (ea, eb, ec) in enumerate(((a - 1, b, c), (a, b - 1, c), (a, b, c - 1))):
            coef = (a, b, c)[k]
            if coef == 0:
                continue
            G[:, j, k] = coef * u[:, 0] ** ea * u[:, 1] ** eb * u[:, 2] ** ec / h
    return G


PAIRS = [(i, j) for i in range(3) for j in range(i + 1, 3)]


def solve(problem, d, h=0.25, n_pts=500, seed=0, starts=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_pts, 3))
    x = P0 + h * x / np.linalg.norm(x, axis=1)[:, None] * rng.random(n_pts)[:, None] ** (1 / 3)
    M = M_planted(x, h) if problem == "planted" else M_true(x)
    rows = (0, 1) if problem == "leaf" else (0, 1, 2)
    M = M[:, rows, :]
    nr = len(rows)
    G = basis_grad(x, h, d)                      # (p, nb, 3)
    nb = G.shape[1]
    scale = np.sqrt(np.mean(M ** 2))
    row_pairs = [(i, j) for i in range(nr) for j in range(i + 1, nr)]

    def unpack(c):
        return c.reshape(nr, nb)

    def N_of(c):
        return M - np.einsum("rb,pbk->prk", unpack(c), G)

    def resid(c):
        N = N_of(c)
        out = []
        for (i, j) in row_pairs:
            for (k, l) in PAIRS:
                out.append(N[:, i, k] * N[:, j, l] - N[:, i, l] * N[:, j, k])
        return np.concatenate(out) / scale ** 2

    def jac(c):
        N = N_of(c)
        J = np.zeros((len(row_pairs) * 3 * n_pts, nr * nb))
        r = 0
        for (i, j) in row_pairs:
            for (k, l) in PAIRS:
                sl = slice(r * n_pts, (r + 1) * n_pts)
                # d/dc of N[i,k] N[j,l] - N[i,l] N[j,k]; dN[row, k]/dc[row, b] = -G[:, b, k]
                J[sl, i * nb:(i + 1) * nb] += -G[:, :, k] * N[:, j, l][:, None] + G[:, :, l] * N[:, j, k][:, None]
                J[sl, j * nb:(j + 1) * nb] += -G[:, :, l] * N[:, i, k][:, None] + G[:, :, k] * N[:, i, l][:, None]
                r += 1
        return J / scale ** 2

    best = None
    for s in range(starts):
        c0 = np.zeros(nr * nb) if s == 0 else 0.3 * scale * h * rng.normal(size=nr * nb)
        sol = least_squares(resid, c0, jac=jac, method="lm", max_nfev=400, xtol=1e-15, ftol=1e-15, gtol=1e-15)
        rms = float(np.sqrt(np.mean(sol.fun ** 2)))
        if best is None or rms < best[0]:
            best = (rms, sol.x)
    rms, c = best
    # how far from rank 1, as singular values, on fresh points
    xt = rng.normal(size=(300, 3))
    xt = P0 + h * xt / np.linalg.norm(xt, axis=1)[:, None] * rng.random(300)[:, None] ** (1 / 3)
    Mt = (M_planted(xt, h) if problem == "planted" else M_true(xt))[:, rows, :]
    Nt = Mt - np.einsum("rb,pbk->prk", unpack(c), basis_grad(xt, h, d))
    sv = np.linalg.svd(Nt, compute_uv=False)
    return dict(problem=problem, degree=d, rms_minor=rms, s2_over_s1=float(np.median(sv[:, 1] / sv[:, 0])),
                s1=float(np.median(sv[:, 0])) / scale, n_coef=nr * nb)


def main(degrees=(2, 3, 4, 5, 6), h=0.25):
    out = []
    print(f"ball of radius {h} around {P0.tolist()}; residual = RMS of 2x2 minors, scaled; "
          f"s2/s1 = median ratio of second to first singular value of M - D Psi on fresh points")
    for problem in ("planted", "leaf", "full"):
        for d in degrees:
            t0 = time.perf_counter()
            r = solve(problem, d, h=h)
            r["seconds"] = time.perf_counter() - t0
            out.append(r)
            print(f"{problem:8s} degree {d}: {r['n_coef']:4d} coefficients, residual {r['rms_minor']:.2e}, "
                  f"s2/s1 {r['s2_over_s1']:.2e}, s1 {r['s1']:.2f}  ({r['seconds']:.0f} s)", flush=True)
    return out


if __name__ == "__main__":
    import json
    res = main()
    path = os.path.join(os.path.dirname(__file__), "results", "n8_flat_search.json")
    json.dump(res, open(path, "w"))
