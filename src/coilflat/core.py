"""Flat map between the accumulated-field curve b(s) and the wire r(s).

Units: K defaults to 1, i.e. b is measured in units of K = mu0/(4 pi).
The physical accumulated field per unit current is K_SI * b.

Conventions (theory.md Section 3):
    b' = K (rho x rho') / |rho|^3,      rho = r - A
    r  = A + eps K tau_b B_b = A + eps K (b''' . c) c / |c|^3,   c = b' x b''

Derivative stacks: an array d[..., 3, j] holds the j-th derivative along the
last axis.  Field stacks start at b' (index 0 <-> b^(1)); wire stacks start at
r (index 0 <-> r^(0)).
"""
from dataclasses import dataclass

import numpy as np

from . import series as S

K_SI = 1e-7  # mu0 / (4 pi) in T m / A


# ---------------------------------------------------------------- flat map

def field_jet_from_wire(rd, A=0.0, K=1.0):
    """Wire derivatives r^(0..J) -> field derivatives b^(1..J).

    rd: (..., 3, J+1).  Returns (..., 3, J) with index j <-> b^(j+1).
    """
    J = rd.shape[-1] - 1
    p = J - 1
    rho = S.derivs_to_taylor(rd, 0, p).copy()
    rho[..., 0] = rho[..., 0] - np.asarray(A, dtype=float)
    rho1 = S.derivs_to_taylor(rd, 1, p)
    q = S.dot(rho, rho)
    b1 = K * S.scale(S.cross(rho, rho1), S.power(q, -1.5))
    return S.taylor_to_derivs(b1)


def wire_jet_from_field(bd, A=0.0, eps=1.0, K=1.0):
    """Field derivatives b^(1..m) -> wire derivatives r^(0..m-3).

    bd: (..., 3, m) with index j <-> b^(j+1), m >= 3.
    eps: +1 / -1 or an array broadcastable to the leading axes.
    Returns (..., 3, m-2) with index j <-> r^(j).
    """
    m = bd.shape[-1]
    p = m - 3
    b1 = S.derivs_to_taylor(bd, 0, p)
    b2 = S.derivs_to_taylor(bd, 1, p)
    b3 = S.derivs_to_taylor(bd, 2, p)
    c = S.cross(b1, b2)
    q = S.dot(c, c)
    D = S.dot(b3, c)
    r = K * S.scale(c, S.mul(D, S.power(q, -1.5)))
    r = r * np.asarray(eps, dtype=float)[..., None, None]
    r[..., 0] = r[..., 0] + np.asarray(A, dtype=float)
    return S.taylor_to_derivs(r)


def branch_sign(rd0, bd, A=0.0):
    """eps = sign((r - A) . (b' x b'')) for a known wire point rd0 (..., 3)."""
    c = np.cross(bd[..., 0], bd[..., 1])
    return np.sign(np.sum((rd0 - np.asarray(A, dtype=float)) * c, axis=-1))


def frenet(bd):
    """Speed, curvature and torsion of the field curve from b', b'', b'''."""
    b1, b2, b3 = bd[..., 0], bd[..., 1], bd[..., 2]
    c = np.cross(b1, b2)
    cn = np.linalg.norm(c, axis=-1)
    v = np.linalg.norm(b1, axis=-1)
    kappa = cn / v ** 3
    tau = np.sum(b3 * c, axis=-1) / cn ** 2
    return v, kappa, tau


def wire_speed_curvature(rd):
    """|r'| and curvature of the wire from r', r'' (rd index 1, 2)."""
    r1, r2 = rd[..., 1], rd[..., 2]
    sp = np.linalg.norm(r1, axis=-1)
    return sp, np.linalg.norm(np.cross(r1, r2), axis=-1) / sp ** 3


# ------------------------------------------------- Biot-Savart quadrature

def segment_field(p1, p2, A=0.0, K=1.0):
    """Exact field per unit current of a straight segment p1 -> p2 at A."""
    a = p1 - np.asarray(A, dtype=float)
    b = p2 - np.asarray(A, dtype=float)
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    ab = np.sum(a * b, axis=-1, keepdims=True)
    return K * np.cross(a, b) * (na + nb) / (na * nb * (na * nb + ab))


def accumulate_field(wire, s_edges, A=0.0, K=1.0, order=20):
    """b at each panel edge by Gauss-Legendre quadrature of Biot-Savart.

    wire(s) -> (r, r') with shapes (len(s), 3).  Returns (len(s_edges), 3),
    with b = 0 at s_edges[0].
    """
    x, w = np.polynomial.legendre.leggauss(order)
    s_edges = np.asarray(s_edges, dtype=float)
    a, b = s_edges[:-1], s_edges[1:]
    h = 0.5 * (b - a)
    s = (0.5 * (a + b))[:, None] + h[:, None] * x[None, :]
    r, r1 = wire(s.ravel())
    rho = r - np.asarray(A, dtype=float)
    f = K * np.cross(rho, r1) / np.linalg.norm(rho, axis=-1, keepdims=True) ** 3
    f = f.reshape(len(a), order, 3)
    panels = np.einsum("pqc,q->pc", f, w) * h[:, None]
    return np.vstack([np.zeros(3), np.cumsum(panels, axis=0)])


# ------------------------------------------------------- closed-form BVP

class PolyPath:
    """Polynomial flat-output path y(t) on [0, T], monomial coefficients."""

    def __init__(self, coef, T):
        self.coef = np.asarray(coef, dtype=float)  # (deg+1, n)
        self.T = float(T)

    def derivs(self, t, upto):
        """Stack of derivatives y^(0..upto): shape (len(t), n, upto+1)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        deg = self.coef.shape[0] - 1
        out = np.zeros((len(t), self.coef.shape[1], upto + 1))
        c = self.coef.copy()
        for j in range(upto + 1):
            if c.shape[0] == 0:
                break
            pw = t[:, None] ** np.arange(c.shape[0])[None, :]
            out[:, :, j] = pw @ c
            c = c[1:] * np.arange(1, c.shape[0])[:, None]
        return out


def bvp_hermite(z0, zf, T):
    """Minimum-integral-|y^(r)|^2 connection of flat states over duration T.

    z0, zf: (r, n) arrays holding y, y', ..., y^(r-1).  The optimum of the
    FLASK fixed-time LQ problem with R = I is the degree-(2r-1) polynomial
    matching both jets; solved here as a Hermite interpolation in u = t/T.
    """
    z0 = np.asarray(z0, dtype=float)
    zf = np.asarray(zf, dtype=float)
    r, n = z0.shape
    from math import factorial
    Tp = T ** np.arange(r)[:, None]
    a = np.zeros((2 * r, n))  # coefficients in u
    a[:r] = z0 * Tp / np.array([factorial(j) for j in range(r)])[:, None]
    M = np.zeros((r, 2 * r))
    for i in range(r):
        for j in range(i, 2 * r):
            M[i, j] = factorial(j) / factorial(j - i)
    rhs = zf * Tp - M[:, :r] @ a[:r]
    a[r:] = np.linalg.solve(M[:, r:], rhs)
    coef = a / (T ** np.arange(2 * r))[:, None]
    return PolyPath(coef, T)


def _expA(r, t):
    from math import factorial
    E = np.zeros((r, r))
    for i in range(r):
        for j in range(i, r):
            E[i, j] = t ** (j - i) / factorial(j - i)
    return E


def gramian(r, T):
    from math import factorial
    G = np.zeros((r, r))
    for i in range(r):
        for j in range(r):
            e = 2 * r - 1 - i - j
            G[i, j] = T ** e / (factorial(r - 1 - i) * factorial(r - 1 - j) * e)
    return G


def bvp_gramian_state(z0, zf, T, t):
    """FLASK Eq. (25): z(t) = e^{At} z0 + G_t e^{A'(T-t)} G_T^{-1} d_T."""
    z0 = np.asarray(z0, dtype=float)
    zf = np.asarray(zf, dtype=float)
    r = z0.shape[0]
    d = zf - _expA(r, T) @ z0
    lam = np.linalg.solve(gramian(r, T), d)
    return _expA(r, t) @ z0 + gramian(r, t) @ _expA(r, T - t).T @ lam


def bvp_cost(z0, zf, T, rho=0.0):
    """FLASK Eq. (24) with R = I: d' G^{-1} d + rho T."""
    z0 = np.asarray(z0, dtype=float)
    zf = np.asarray(zf, dtype=float)
    r = z0.shape[0]
    d = zf - _expA(r, T) @ z0
    return float(np.sum(d * np.linalg.solve(gramian(r, T), d))) + rho * T


# ------------------------------------------------ path -> wire, validity

@dataclass
class Limits:
    v_min: float = 0.0          # lower bound on |b'|
    kappa_b_min: float = 0.0    # lower bound on curvature of b
    R_min: float = 0.0          # distance bounds on |r - A| = K tau_b
    R_max: float = np.inf
    kappa_wire_max: float = np.inf  # bend-radius limit, 1 / radius


def path_wire(path, t, A=0.0, eps=1.0, K=1.0, wire_order=2):
    """Evaluate a flat path and its wire.  Returns (bd, rd).

    bd: (len(t), 3, wire_order+3) = b^(1..);  rd: (len(t), 3, wire_order+1).
    """
    y = path.derivs(t, wire_order + 3)
    bd = y[:, :, 1:]
    return bd, wire_jet_from_field(bd, A=A, eps=eps, K=K)


def check_path(path, limits, n_samples=64, A=0.0, eps=1.0, K=1.0):
    """Sampled validity of a flat path.  Returns (ok, dict of per-test masks)."""
    t = np.linspace(0.0, path.T, n_samples)
    bd, rd = path_wire(path, t, A=A, eps=eps, K=K, wire_order=2)
    v, kappa, tau = frenet(bd)
    R = K * tau
    with np.errstate(invalid="ignore", divide="ignore"):
        _, kw = wire_speed_curvature(rd)
        tests = {
            "speed": v >= limits.v_min,
            "curvature_b": kappa >= limits.kappa_b_min,
            "torsion": tau > 0,
            "distance": (R >= limits.R_min) & (R <= limits.R_max),
            "bend": kw <= limits.kappa_wire_max,
        }
    tests = {k: np.where(np.isfinite(v), m, False) for k, m in tests.items()}
    return all(m.all() for m in tests.values()), tests


def path_wire_length(path, A=0.0, eps=1.0, K=1.0, panels=16, order=12):
    """Length of the reconstructed wire along a flat path (Gauss-Legendre)."""
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0.0, path.T, panels + 1)
    h = 0.5 * np.diff(edges)
    t = (0.5 * (edges[:-1] + edges[1:]))[:, None] + h[:, None] * x[None, :]
    _, rd = path_wire(path, t.ravel(), A=A, eps=eps, K=K, wire_order=1)
    sp = np.linalg.norm(rd[:, :, 1], axis=-1).reshape(panels, order)
    return float(np.sum((sp @ w) * h))
