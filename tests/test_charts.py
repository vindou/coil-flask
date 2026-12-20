import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import coilflat as cf  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.charts import Chart  # noqa: E402


def test_chart_roundtrip_and_side():
    rng = np.random.default_rng(0)
    for sigma in (1.0, -1.0):
        ch = Chart(rng.normal(size=3), sigma)
        x = rng.normal(size=(5, 3))
        assert np.allclose(ch.to_world(ch.to_chart(x)), x)
        assert np.allclose(ch.to_chart(sigma * ch.axis), [0, 0, 1])


def test_branch_in_any_chart_matches_biot_savart():
    """Either side, either direction of travel: world field = Q^T (chart field)."""
    rng = np.random.default_rng(1)
    for sigma in (1.0, -1.0):
        for direction in (1.0, -1.0):
            ch = Chart(rng.normal(size=3), sigma)
            taus = 0.3 + np.cumsum(np.concatenate([[0.0], rng.uniform(0.04, 0.1, size=6)]))
            P = np.cumsum(0.08 * rng.normal(size=(7, 2)), axis=0) + np.array([0.5, 0.2])
            dP = np.gradient(P, taus, axis=0)
            if direction < 0:
                taus, P, dP = taus[::-1], P[::-1], dP[::-1]
            br = pl.TauBranch(taus, P, dP)
            f = []
            for n in (400, 800):
                pts = ch.to_world(br.wire(br.sample_taus(n), order=0)[:, :, 0])
                f.append(cf.segment_field(pts[:-1], pts[1:]).sum(axis=0))
            assert np.allclose((4 * f[1] - f[0]) / 3, ch.field_to_world(br.field()), atol=1e-9)
            assert br.axial_and_length()[1] > 0


def test_closed_coil():
    import n4_closed_coil as cc
    o = cc.main(save=False)
    g = o["glued"]
    assert g["closed_form_vs_bs"] < 1e-10
    assert all(j["gap"] < 1e-12 and j["tangent_angle_deg"] < 1e-4 for j in g["junctions"])
    assert abs(g["length"] - o["reference"]["length"]) < 1e-3
    small = o["corrections"][0]
    assert small["solved"] and small["error_extrap"] < 1e-10 and small["max_curvature"] < 2.0
