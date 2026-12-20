"""M2b: Type C of m2_validity.py again, with the endpoint field value left free.

The intermediate value of b is not a design requirement, so choose b_f to
minimise the steering cost d' G^{-1} d (closed form: one linear solve).
Also reports the steering cost relative to that of the same-wire connection.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat.core import _expA, gramian  # noqa: E402
from coilflat.testwires import TrigWire  # noqa: E402
import m2_validity as m2  # noqa: E402


def free_field_endpoint(z0, zf, T):
    """Replace zf[0] by the value minimising the LQ cost over duration T."""
    r = z0.shape[0]
    Gi = np.linalg.inv(gramian(r, T))
    d = zf - _expA(r, T) @ z0
    d0 = -(Gi[0, 1:] @ d[1:]) / Gi[0, 0]
    out = zf.copy()
    out[0] = (_expA(r, T) @ z0)[0] + d0
    return out


def run(n_pairs=300, seed=1, orders=(4, 5, 6)):
    rng = np.random.default_rng(seed)
    print("end on a perturbed copy of the wire; b_f free (min cost). T1/T2/T3, then median cost ratio vs same-wire connection")
    for gap in (0.2, 0.4):
        for delta in (0.003, 0.01, 0.03, 0.1, 0.3):
            res = {r: np.zeros(3) for r in orders}
            ratio = {r: [] for r in orders}
            n = 0
            while n < n_pairs:
                w = TrigWire(rng)
                s0 = rng.uniform(0, 2 * np.pi)
                if not m2.wire_tiers(w, np.linspace(s0, s0 + gap, m2.NS))[2]:
                    continue
                w2 = m2.perturbed(w, rng, delta)
                if not m2.wire_tiers(w2, np.array([s0 + gap]))[2]:
                    continue
                n += 1
                bT = cf.accumulate_field(w, np.linspace(s0, s0 + gap, 9), order=20)[-1]
                r0 = w.derivs([s0], 0)[0, :, 0]
                for r in orders:
                    z0, bd0 = m2.flat_state(w, s0, r, np.zeros(3))
                    z_same, _ = m2.flat_state(w, s0 + gap, r, bT)
                    zf, _ = m2.flat_state(w2, s0 + gap, r, bT)
                    zf = free_field_endpoint(z0, zf, gap)
                    ok, _ = m2.path_tiers(cf.bvp_hermite(z0, zf, gap), cf.branch_sign(r0, bd0))
                    res[r] += ok
                    ratio[r].append(cf.bvp_cost(z0, zf, gap) / cf.bvp_cost(z0, z_same, gap))
            print(f"gap {gap:3.1f} delta {delta:5.3f}:  " + "  ".join(
                f"r={r}: {res[r][0]/n:.2f}/{res[r][1]/n:.2f}/{res[r][2]/n:.2f} cost x{np.median(ratio[r]):.1e}"
                for r in orders))


if __name__ == "__main__":
    run()
