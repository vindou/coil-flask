"""M4b: are bend-radius failures in case C a property of the endpoint pair?

Baseline: connect the same two endpoints directly in wire space with a cubic
Hermite curve (position and tangent matched, same duration) and apply the same
distance and curvature limits.  Compared with the order-2 leaf connection.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
import m4_leaf_validity as m4  # noqa: E402
from m2_validity import perturbed, R_MIN, R_MAX, KAPPA_MAX, NS  # noqa: E402
from m2b_free_field import free_field_endpoint  # noqa: E402


def run(n=300, seed=3):
    rng = np.random.default_rng(seed)
    print("fraction meeting distance + bend limits: wire-space cubic | leaf r=2 (field free) | both | leaf only")
    for gap in (0.2, 0.4):
        for delta in (0.01, 0.03, 0.1, 0.3):
            cnt = np.zeros(4)
            k = 0
            while k < n:
                w, s0 = m4.sample_segment(rng, gap)
                w2 = perturbed(w, rng, delta)
                if not m4.wire_ok(w2, np.array([s0 + gap, s0 + gap + 1e-3])):
                    continue
                from coilflat import leaf
                y1a = leaf.output_jet_from_wire(w.derivs([s0], 1))[0, 0]
                y1b = leaf.output_jet_from_wire(w2.derivs([s0 + gap], 1))[0, 0]
                if np.sign(y1b[0] - y1a[0]) != np.sign(y1a[1]) or np.sign(y1b[1]) != np.sign(y1a[1]):
                    continue
                k += 1
                a = w.derivs([s0], 1)[0]
                b = w2.derivs([s0 + gap], 1)[0]
                hp = cf.bvp_hermite(a.T, b.T, gap)            # cubic in wire space
                rd = hp.derivs(np.linspace(0, gap, NS), 2)
                R = np.linalg.norm(rd[:, :, 0], axis=1)
                _, kw = cf.wire_speed_curvature(rd)
                base = bool(np.all((R >= R_MIN) & (R <= R_MAX) & (kw <= KAPPA_MAX)))
                z0 = m4.flat_state(w, s0, 2, np.zeros(2))
                zf = m4.flat_state(w2, s0 + gap, 2, np.zeros(2))
                zf[:, 1:] = free_field_endpoint(z0[:, 1:], zf[:, 1:], gap)
                ref = 0.5 * (abs(z0[1, 0]) + abs(zf[1, 0]))
                ok, _ = m4.path_tiers(cf.bvp_hermite(z0, zf, gap), ref)
                cnt += [base, ok[2], base and ok[2], ok[2] and not base]
            print(f"gap {gap:3.1f} delta {delta:5.3f}:  " + " | ".join(f"{c/n:.2f}" for c in cnt))


if __name__ == "__main__":
    run()
