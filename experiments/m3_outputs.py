"""M3: alternative flat outputs.

(1) growth vector of the coil system (symbolic)
(2) symmetries of the system (symbolic); an output invariant under a
    one-parameter symmetry cannot be flat
(3) the 'leaf' output
        y1 = z^2 / R^3
        y2 = b_x + K y z / R^3
        y3 = b_y - K x z / R^3
    (A at the origin, axis e = z).  Symbolic identities, and a physical test:
    pick an arbitrary y(t), rebuild the wire from y and its FIRST derivative,
    integrate Biot-Savart, compare b_x and b_y.
(4) the output (n, c.b): wire from first derivatives, one field component.
"""
import os
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402


# ------------------------------------------------------------ (1) growth

def growth_vector():
    x, y, z, bx, by, bz, K = sp.symbols("x y z b_x b_y b_z K", real=True)
    X = sp.Matrix([x, y, z, bx, by, bz])
    rho = sp.Matrix([x, y, z])
    R = sp.sqrt(x ** 2 + y ** 2 + z ** 2)

    def g(u):
        return sp.Matrix.vstack(u, K * rho.cross(u) / R ** 3)

    G = [g(sp.Matrix(e)) for e in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]

    def bracket(f, h):
        return h.jacobian(X) * f - f.jacobian(X) * h

    Br = [bracket(G[i], G[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    pt = {x: sp.Rational(3, 10), y: sp.Rational(-7, 10), z: sp.Rational(11, 10), K: 1}
    r1 = sp.Matrix.hstack(*G).subs(pt).rank()
    r2 = sp.Matrix.hstack(*G, *Br).subs(pt).rank()
    # bracket structure: [g_i, g_j] = eps_ijk (0, Hess(K/R) e_k) up to sign
    H = sp.hessian(K / R, [x, y, z])
    resid = []
    for (i, j, k, s), B in zip(((0, 1, 2, 1), (0, 2, 1, -1), (1, 2, 0, 1)), Br):
        top = B[:3, :]
        bot = B[3:, :]
        ratio = sp.simplify(bot - s * H[:, k])     # try one sign
        ratio2 = sp.simplify(bot + s * H[:, k])    # and the other
        resid.append((list(top), ratio == sp.zeros(3, 1), ratio2 == sp.zeros(3, 1)))
    return r1, r2, resid, sp.simplify(H.det().subs(K, 1))


# ---------------------------------------------------------- (2) symmetries

def symmetries():
    """M(rho) u = K rho x u / R^3.  Returns residuals that must vanish."""
    x, y, z, u1, u2, u3, lam, th = sp.symbols("x y z u1 u2 u3 lambda theta", positive=True)
    rho = sp.Matrix([x, y, z])
    u = sp.Matrix([u1, u2, u3])

    def M(p, v):
        return p.cross(v) / sp.sqrt(p.dot(p)) ** 3

    # scaling: rho -> lam rho gives b' -> b' / lam
    scale = sp.simplify(M(lam * rho, lam * u) - M(rho, u) / lam)
    # rotation about z (rotations about the other axes follow by relabelling)
    Q = sp.Matrix([[sp.cos(th), -sp.sin(th), 0], [sp.sin(th), sp.cos(th), 0], [0, 0, 1]])
    rot = sp.simplify(M(Q * rho, Q * u) - Q * M(rho, u))
    return list(scale), list(rot)


# -------------------------------------------------------- (3) leaf output

def leaf_identities():
    """F_x - grad(Psi_x) = K (y/z) grad(y1), and the same for the y component,
    where F_c is the row of M giving b_c' = F_c . rho'."""
    x, y, z, K = sp.symbols("x y z K", positive=True)
    R = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
    y1 = z ** 2 / R ** 3
    grad = lambda f: sp.Matrix([sp.diff(f, v) for v in (x, y, z)])  # noqa: E731
    Fx = K * sp.Matrix([0, -z, y]) / R ** 3     # e_x x rho
    Fy = K * sp.Matrix([z, 0, -x]) / R ** 3     # e_y x rho
    Psix = -K * y * z / R ** 3
    Psiy = K * x * z / R ** 3
    rx = (Fx - grad(Psix) - K * (y / z) * grad(y1)).applyfunc(sp.simplify)
    ry = (Fy - grad(Psiy) + K * (x / z) * grad(y1)).applyfunc(sp.simplify)
    return list(rx), list(ry)


def leaf_wire(y, yd, K=1.0):
    """Wire position from the leaf output and its first derivative (z > 0)."""
    p = yd[:, 1] / (K * yd[:, 0])        # y / z
    q = -yd[:, 2] / (K * yd[:, 0])       # x / z
    c2 = 1.0 / (1.0 + p ** 2 + q ** 2)   # cos^2(theta)
    R = c2 / y[:, 0]
    zc = R * np.sqrt(c2)
    return np.stack([q * zc, p * zc, zc], axis=1)


def leaf_physical_test(n_cases=20, seed=0):
    """Arbitrary polynomial y(t) -> wire -> Biot-Savart -> compare b_x, b_y."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    orders = []
    for _ in range(n_cases):
        # y1 positive and strictly increasing; y2, y3 arbitrary cubics
        c1 = np.array([0.15 + 0.1 * rng.random(), 0.1 + 0.1 * rng.random(), 0.05 * rng.random()])
        c2 = 0.3 * rng.normal(size=4)
        c3 = 0.3 * rng.normal(size=4)

        def yfun(t):
            Y = np.stack([np.polyval(c1[::-1], t), np.polyval(c2[::-1], t), np.polyval(c3[::-1], t)], axis=1)
            Yd = np.stack([np.polyval(np.polyder(c1[::-1]), t), np.polyval(np.polyder(c2[::-1]), t),
                           np.polyval(np.polyder(c3[::-1]), t)], axis=1)
            return Y, Yd

        errs = []
        for n in (2000, 4000):
            t = np.linspace(0.0, 1.0, n + 1)
            Y, Yd = yfun(t)
            P = leaf_wire(Y, Yd)
            b = cf.segment_field(P[:-1], P[1:]).sum(axis=0)      # exact polyline field
            R = np.linalg.norm(P, axis=1)
            psi = np.stack([-P[:, 1] * P[:, 2] / R ** 3, P[:, 0] * P[:, 2] / R ** 3], axis=1)
            # prediction: b_x = y2 + Psi_x, b_y = y3 + Psi_y (differences over the path)
            pred = (Y[-1, 1:] + psi[-1]) - (Y[0, 1:] + psi[0])
            errs.append(np.linalg.norm(b[:2] - pred))
        worst = max(worst, errs[1] / np.linalg.norm(pred))
        orders.append(errs[0] / errs[1])
    return worst, float(np.median(orders))


# ------------------------------------------------- (4) (n, c.b) output

def n_phi_test(seed=1):
    """R = K c.(n x n') / phi' with phi = c.b, on random wires."""
    from coilflat.testwires import TrigWire
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(10):
        w = TrigWire(rng)
        s = np.linspace(0.2, 6.0, 40)
        rd = w.derivs(s, 2)
        r, r1 = rd[:, :, 0], rd[:, :, 1]
        R = np.linalg.norm(r, axis=1)
        n = r / R[:, None]
        n1 = (r1 - n * np.sum(n * r1, axis=1)[:, None]) / R[:, None]
        c = rng.normal(size=3)
        c /= np.linalg.norm(c)
        phi1 = cf.field_jet_from_wire(rd[:, :, :2])[:, :, 0] @ c
        num = np.cross(n, n1) @ c
        ok = np.abs(phi1) > 1e-3
        worst = max(worst, np.abs(num[ok] / phi1[ok] - R[ok]).max())
    return worst


if __name__ == "__main__":
    r1, r2, resid, hdet = growth_vector()
    print("growth vector:", (r1, r2), "| det Hess(1/R) =", hdet)
    for top, plus, minus in resid:
        print("  bracket: r-part", top, "| b-part = +H e_k:", plus, " = -H e_k:", minus)
    print("symmetry residuals (scaling, rotation):", symmetries())
    print("leaf identities residuals:", leaf_identities())
    worst, order = leaf_physical_test()
    print(f"leaf output vs Biot-Savart: worst rel error {worst:.2e}; error ratio on refinement {order:.2f} (4 = second order)")
    print(f"(n, c.b): worst |R_rec - R| = {n_phi_test():.2e}")
