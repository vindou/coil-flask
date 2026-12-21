"""Axial field in the tau gauge as a bilinear form (theory.md eq. 3.8).

In a chart, x = q z and y = p z, so x y' - y x' = z^2 (q p' - p q'), and with
tau = z^2 / R^3

    b_z = K * integral of tau (q p' - p q') dtau,

taken along the wire (from the first knot to the last, whichever way tau
runs).  For a C^1 piecewise-cubic P(tau) this is a polynomial integral and
b_z = K * Q^T A Pv with Q = (q knot values, q knot slopes), Pv likewise for
p, and A an antisymmetric matrix that depends on the knots alone.  With q
fixed, b_z is linear in p, and the other way round.
"""
import numpy as np
from numpy.polynomial import polynomial as npoly

# Cubic Hermite basis on u in [0, 1], coefficients in increasing powers:
# value at 0, value at 1, slope at 0 (times h), slope at 1 (times h).
_H = [np.array([1.0, 0.0, -3.0, 2.0]), np.array([0.0, 0.0, 3.0, -2.0]),
      np.array([0.0, 1.0, -2.0, 1.0]), np.array([0.0, 0.0, -1.0, 1.0])]


def _unit_matrices():
    """M0[i, j] = integral over [0,1] of (H_i H_j' - H_j H_i') du; M1 the same with weight u.  Exact."""
    M0, M1 = np.zeros((4, 4)), np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            w = npoly.polysub(npoly.polymul(_H[i], npoly.polyder(_H[j])), npoly.polymul(_H[j], npoly.polyder(_H[i])))
            M0[i, j] = npoly.polyval(1.0, npoly.polyint(w))
            M1[i, j] = npoly.polyval(1.0, npoly.polyint(npoly.polymul([0.0, 1.0], w)))
    return M0, M1


_M0, _M1 = _unit_matrices()


def axial_matrix(taus):
    """A (2n, 2n) with b_z / K = Q^T A Pv, where Q = concat(q values, q slopes)
    at the n knots and Pv the same for p.  A is antisymmetric."""
    taus = np.asarray(taus, float)
    n = len(taus)
    A = np.zeros((2 * n, 2 * n))
    for k in range(n - 1):
        h = taus[k + 1] - taus[k]
        # on the interval tau = taus[k] + h u, d tau = h du, d/dtau = (1/h) d/du:
        # integral of tau (phi_i phi_j' - phi_j phi_i') dtau = integral of (taus[k] + h u)(H_i H_j,u - H_j H_i,u) du
        loc = taus[k] * _M0 + h * _M1
        s = np.array([1.0, 1.0, h, h])               # slope dofs enter as h * slope
        loc = loc * s[:, None] * s[None, :]
        idx = np.array([k, k + 1, n + k, n + k + 1])
        A[np.ix_(idx, idx)] += loc
    return A


def axial_exact(taus, P, dP, K=1.0):
    """b_z of a C^1 piecewise-cubic branch, exactly."""
    A = axial_matrix(taus)
    P, dP = np.asarray(P, float), np.asarray(dP, float)
    return float(K * np.concatenate([P[:, 0], dP[:, 0]]) @ A @ np.concatenate([P[:, 1], dP[:, 1]]))


def axial_gradient(taus, P, dP, K=1.0):
    """Gradient of b_z in the knot values and slopes: (dq, dqs, dp, dps), each (n,)."""
    A = axial_matrix(taus)
    P, dP = np.asarray(P, float), np.asarray(dP, float)
    n = len(P)
    Q = np.concatenate([P[:, 0], dP[:, 0]])
    Pv = np.concatenate([P[:, 1], dP[:, 1]])
    gq, gp = K * (A @ Pv), K * (A.T @ Q)
    return gq[:n], gq[n:], gp[:n], gp[n:]
