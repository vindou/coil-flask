"""Q0: the axial field as an exact bilinear form."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import axial as ax  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.charts import Chart  # noqa: E402


def _branch(rng, decreasing):
    n = int(rng.integers(2, 7))
    taus = np.sort(rng.uniform(0.15, 1.2, n))
    while np.min(np.diff(taus)) < 0.03:
        taus = np.sort(rng.uniform(0.15, 1.2, n))
    if decreasing:
        taus = taus[::-1].copy()
    return pl.TauBranch(taus, rng.normal(0, 0.6, (n, 2)), rng.normal(0, 0.8, (n, 2)))


def test_matrix_is_antisymmetric():
    A = ax.axial_matrix([0.2, 0.35, 0.7, 0.75])
    assert np.abs(A + A.T).max() < 1e-14


def test_exact_matches_quadrature_both_directions():
    rng = np.random.default_rng(0)
    worst = 0.0
    for k in range(200):
        b = _branch(rng, decreasing=k % 2 == 1)
        worst = max(worst, abs(ax.axial_exact(b.taus, b.P, b.dP) - b.axial_and_length()[0]))
    assert worst < 1e-12


def test_exact_matches_biot_savart_in_world_on_both_sides():
    rng = np.random.default_rng(1)
    for k in range(6):
        b = _branch(rng, decreasing=k % 2 == 1)
        axis = rng.normal(size=3)
        chart = Chart(axis / np.linalg.norm(axis), sigma=1.0 if k < 3 else -1.0)
        f = []
        for m in (400, 800):
            pts = chart.to_world(b.wire(b.sample_taus(m), order=0)[:, :, 0])
            f.append(cf.segment_field(pts[:-1], pts[1:], K=1.0).sum(axis=0))
        world = (4 * f[1] - f[0]) / 3
        mine = chart.field_to_world(np.append(b.transverse_field(), ax.axial_exact(b.taus, b.P, b.dP)))
        assert np.linalg.norm(world - mine) < 1e-7


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(2)
    b = _branch(rng, False)
    g = ax.axial_gradient(b.taus, b.P, b.dP)
    h = 1e-6
    for which, (arr, col) in enumerate(((b.P, 0), (b.dP, 0), (b.P, 1), (b.dP, 1))):
        for i in range(len(b.taus)):
            P, dP = b.P.copy(), b.dP.copy()
            (P if arr is b.P else dP)[i, col] += h
            fd = (ax.axial_exact(b.taus, P, dP) - ax.axial_exact(b.taus, b.P, b.dP)) / h
            assert abs(fd - g[which][i]) < 1e-5


def test_linear_in_p_for_fixed_q():
    rng = np.random.default_rng(3)
    b = _branch(rng, False)
    p2, dp2 = rng.normal(size=len(b.taus)), rng.normal(size=len(b.taus))
    f = lambda p, dp: ax.axial_exact(b.taus, np.stack([b.P[:, 0], p], 1), np.stack([b.dP[:, 0], dp], 1))
    assert abs(f(b.P[:, 1] + 2 * p2, b.dP[:, 1] + 2 * dp2) - f(b.P[:, 1], b.dP[:, 1]) - 2 * f(p2, dp2)) < 1e-12
    assert abs(f(np.zeros_like(p2), np.zeros_like(p2))) < 1e-15
