"""Truncated Taylor-series arithmetic, vectorised over leading axes.

A scalar series is an array of shape (..., P+1) holding Taylor coefficients
c_k = f^(k)(s) / k!.  A 3-vector series has shape (..., 3, P+1).

Applying the flat map to series gives derivatives of the result to any order
without hand-written derivative formulas.
"""
from math import factorial

import numpy as np


def mul(a, b):
    """Cauchy product of two scalar series truncated to the common order."""
    P = min(a.shape[-1], b.shape[-1])
    out = np.zeros(np.broadcast_shapes(a.shape[:-1], b.shape[:-1]) + (P,))
    for k in range(P):
        for i in range(k + 1):
            out[..., k] += a[..., i] * b[..., k - i]
    return out


def power(a, alpha):
    """a**alpha for a scalar series with a[..., 0] > 0 (real exponent)."""
    P = a.shape[-1]
    out = np.zeros_like(a, dtype=float)
    a0 = a[..., 0]
    out[..., 0] = a0 ** alpha
    for k in range(1, P):
        acc = 0.0
        for i in range(1, k + 1):
            acc = acc + (i * alpha - (k - i)) * a[..., i] * out[..., k - i]
        out[..., k] = acc / (k * a0)
    return out


def dot(u, v):
    """Dot product of two 3-vector series -> scalar series."""
    return sum(mul(u[..., c, :], v[..., c, :]) for c in range(3))


def cross(u, v):
    """Cross product of two 3-vector series -> 3-vector series."""
    x = mul(u[..., 1, :], v[..., 2, :]) - mul(u[..., 2, :], v[..., 1, :])
    y = mul(u[..., 2, :], v[..., 0, :]) - mul(u[..., 0, :], v[..., 2, :])
    z = mul(u[..., 0, :], v[..., 1, :]) - mul(u[..., 1, :], v[..., 0, :])
    return np.stack([x, y, z], axis=-2)


def scale(u, f):
    """3-vector series times scalar series."""
    return np.stack([mul(u[..., c, :], f) for c in range(3)], axis=-2)


def derivs_to_taylor(d, start, order):
    """Series (to `order`) of the `start`-th derivative, from a derivative stack.

    d[..., j] holds the j-th derivative (j = 0..J).  Returns coefficients
    d[..., start + k] / k! for k = 0..order.
    """
    return np.stack([d[..., start + k] / factorial(k) for k in range(order + 1)], axis=-1)


def taylor_to_derivs(c):
    """Taylor coefficients -> derivatives (multiply coefficient k by k!)."""
    f = np.array([factorial(k) for k in range(c.shape[-1])], dtype=float)
    return c * f
