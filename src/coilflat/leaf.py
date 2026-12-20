"""The leaf output (theory.md Section 3.5), axis z, A at the origin.

    y1 = z^2 / R^3
    y2 = b_x + K y z / R^3        with  y2' =  K (y/z) y1'
    y3 = b_y - K x z / R^3        with  y3' = -K (x/z) y1'

Wire position needs y1 and the first derivatives of y; each further wire
derivative needs one more derivative of y.

Derivative stacks: yd[..., c, j] is the j-th derivative of component c.
The values yd[..., 1:, 0] (field-carrying) are never used to build the wire.
"""
import numpy as np

from . import series as S


def output_jet_from_wire(rd, K=1.0):
    """Wire derivatives r^(0..J) -> output derivatives y^(0..J).

    The values of y2, y3 (index 0) are returned as 0: they depend on the
    accumulated field, which the caller supplies.
    """
    J = rd.shape[-1] - 1
    rho = S.derivs_to_taylor(rd, 0, J)
    x, y, z = rho[..., 0, :], rho[..., 1, :], rho[..., 2, :]
    sg = np.sign(z[..., :1])
    q = S.dot(rho, rho)
    y1 = S.mul(S.mul(z, z), S.power(q, -1.5))
    y1d = S.taylor_to_derivs(y1)                       # y1^(0..J)
    out = np.zeros(rd.shape[:-2] + (3, J + 1))
    out[..., 0, :] = y1d
    if J >= 1:
        y1p = S.derivs_to_taylor(y1d, 1, J - 1)        # series of y1'
        zinv = sg * S.power(sg * z[..., :J], -1.0)
        y2p = K * S.mul(S.mul(y[..., :J], zinv), y1p)
        y3p = -K * S.mul(S.mul(x[..., :J], zinv), y1p)
        out[..., 1, 1:] = S.taylor_to_derivs(y2p)
        out[..., 2, 1:] = S.taylor_to_derivs(y3p)
    return out


def wire_jet_from_output(yd, sigma=1.0, K=1.0):
    """Output derivatives y^(0..P) -> wire derivatives r^(0..P-1).

    sigma = sign of z (which side of the plane through A normal to the axis).
    Requires y1 > 0 and y1' != 0.
    """
    P = yd.shape[-1] - 1
    y1 = S.derivs_to_taylor(yd[..., 0, :], 0, P - 1)
    y1p = S.derivs_to_taylor(yd[..., 0, :], 1, P - 1)
    y2p = S.derivs_to_taylor(yd[..., 1, :], 1, P - 1)
    y3p = S.derivs_to_taylor(yd[..., 2, :], 1, P - 1)
    sg = np.sign(y1p[..., :1])
    inv = sg * S.power(sg * y1p, -1.0) / K
    p = S.mul(y2p, inv)                 # y / z
    q = -S.mul(y3p, inv)                # x / z
    one = np.zeros_like(p)
    one[..., 0] = 1.0
    c2 = S.power(one + S.mul(p, p) + S.mul(q, q), -1.0)   # cos^2(theta)
    R = S.mul(c2, S.power(y1, -1.0))
    z = np.asarray(sigma, dtype=float)[..., None] * S.mul(R, S.power(c2, 0.5))
    r = np.stack([S.mul(q, z), S.mul(p, z), z], axis=-2)
    return S.taylor_to_derivs(r)


def axial_field_rate(rd, K=1.0):
    """b_z' = K (x y' - y x') / R^3 from wire derivatives r, r'."""
    r, r1 = rd[..., 0], rd[..., 1]
    R = np.linalg.norm(r, axis=-1)
    return K * (r[..., 0] * r1[..., 1] - r[..., 1] * r1[..., 0]) / R ** 3
