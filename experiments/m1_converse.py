"""M1: converse direction of flatness.

Claim: for smooth b with b' x b'' != 0 and torsion > 0, the wire
r = A + eps K tau_b B_b satisfies b' = K (r-A) x r' / |r-A|^3.

(a) symbolic: three exact polynomial identities that together give the claim
(b) numeric: reconstruct a wire from field curves that were NOT derived from
    any wire, integrate Biot-Savart along it, compare with b.
"""
import os
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402


def symbolic():
    """Residuals of the three identities; each must be identically zero.

    Notation: b1, b2, b3 are the first three derivatives of b.
    c = b1 x b2, q = c.c, D = b3.c, f = D q^(-3/2), rho = eps K f c.
      (1) rho x rho' = eps^2 K^2 f^2 (c x c1)   for any scalars f, f'
      (2) c x c1 = D b1                         where c1 = c' = b1 x b3
      (3) rho.rho = eps^2 K^2 f^2 q
    With eps^2 = 1 these give
      K rho x rho' / |rho|^3 = D b1 / (|f| q^(3/2)) = sign(D) b1.
    """
    K, f, f1, eps = sp.symbols("K f f1 epsilon")
    b1, b2, b3 = (sp.Matrix(sp.symbols(f"b{j}_x b{j}_y b{j}_z")) for j in (1, 2, 3))
    c = b1.cross(b2)
    c1 = b1.cross(b3)
    D = b3.dot(c)
    rho = eps * K * f * c
    rho1 = eps * K * (f1 * c + f * c1)
    r1 = (rho.cross(rho1) - eps ** 2 * K ** 2 * f ** 2 * c.cross(c1)).applyfunc(sp.expand)
    r2 = (c.cross(c1) - D * b1).applyfunc(sp.expand)
    r3 = sp.expand(rho.dot(rho) - eps ** 2 * K ** 2 * f ** 2 * c.dot(c))
    return list(r1), list(r2), r3


class FieldCurve:
    """Helix plus a small trigonometric perturbation; torsion stays positive."""

    def __init__(self, rng, amp=0.08):
        self.pitch = rng.uniform(0.3, 0.9)
        self.k = np.arange(1, 4)
        self.a = amp * rng.normal(size=(3, 3)) / self.k[:, None] ** 2
        self.d = amp * rng.normal(size=(3, 3)) / self.k[:, None] ** 2

    def derivs(self, s, upto):
        s = np.atleast_1d(np.asarray(s, dtype=float))
        out = np.zeros((len(s), 3, upto + 1))
        ks = self.k[None, :] * s[:, None]
        for j in range(upto + 1):
            ph = ks + j * np.pi / 2
            kj = self.k[None, :] ** j
            out[:, :, j] = (kj * np.cos(ph)) @ self.a + (kj * np.sin(ph)) @ self.d
            out[:, 0, j] += np.cos(s + j * np.pi / 2)
            out[:, 1, j] += np.sin(s + j * np.pi / 2)
        out[:, 2, 0] += self.pitch * s
        if upto >= 1:
            out[:, 2, 1] += self.pitch
        return out


def numeric(n_curves=20, seed=0):
    rng = np.random.default_rng(seed)
    worst = 0.0
    used = 0
    A = np.array([0.3, -0.2, 0.5])
    for _ in range(n_curves):
        fc = FieldCurve(rng)
        s0, s1 = 0.0, 5.0
        chk = fc.derivs(np.linspace(s0, s1, 400), 4)[:, :, 1:]
        v, kappa, tau = cf.frenet(chk)
        if not (np.all(tau > 0.05) and np.all(kappa > 0.05)):
            continue
        for eps in (+1.0, -1.0):
            def wire(s):
                rd = cf.wire_jet_from_field(fc.derivs(s, 4)[:, :, 1:], A=A, eps=eps)
                return rd[:, :, 0], rd[:, :, 1]
            b_bs = cf.accumulate_field(wire, np.linspace(s0, s1, 101), A=A, order=20)[-1]
            b_true = fc.derivs([s1], 0)[0, :, 0] - fc.derivs([s0], 0)[0, :, 0]
            worst = max(worst, np.linalg.norm(b_bs - b_true) / np.linalg.norm(b_true))
        used += 1
    return used, worst


if __name__ == "__main__":
    r1, r2, r3 = symbolic()
    print("symbolic residuals (must be zero):", r1, r2, r3)
    used, worst = numeric()
    print(f"numeric: {used} field curves x 2 branches, "
          f"worst rel error of Biot-Savart vs b: {worst:.2e}")
