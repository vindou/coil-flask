import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import coilflat as cf  # noqa: E402
from coilflat import chain as cn  # noqa: E402
from coilflat import junction as jn  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.charts import Chart  # noqa: E402


def two_piece_spec(rng):
    """A first piece in the z chart, then a second piece in a scored chart."""
    z = Chart([0, 0, 1])
    root = (0.3, np.array([0.6, 0.1]), np.array([-1.0, 0.4]), 1.0)
    dts1 = [0.04, 0.05, 0.04]
    acc1 = rng.normal(size=(3, 2)) * 3
    first = cn.rebuild([dict(chart=z, dts=dts1, root=root)], acc1)
    x, t = cn.world_state(z, first[0][1].taus[-1], first[0][1].P[-1], first[0][1].dP[-1], 1.0)
    ch, _, r = jn.choose_chart(x, t, rng, avoid_axis=z.axis)
    dts2 = [r[0] * 0.15, r[0] * 0.15]
    acc2 = rng.normal(size=(2, 2)) * (0.3 / r[0]) ** 2
    return [dict(chart=z, dts=dts1, root=root), dict(chart=ch, dts=dts2)], np.vstack([acc1, acc2])


def bs_field(pieces):
    f = []
    for n in (300, 600):
        p = cn.chain_points(pieces, per_interval=n)
        f.append(cf.segment_field(p[:-1], p[1:]).sum(axis=0))
    return (4 * f[1] - f[0]) / 3


def test_rebuild_is_continuous_and_matches_biot_savart():
    rng = np.random.default_rng(0)
    done = 0
    for _ in range(8):
        spec, accs = two_piece_spec(rng)
        pieces = cn.rebuild(spec, accs)
        if pieces is None:
            continue
        done += 1
        (c1, b1), (c2, b2) = pieces
        x1, t1 = cn.world_state(c1, b1.taus[-1], b1.P[-1], b1.dP[-1], np.sign(b1.taus[-1] - b1.taus[0]))
        x2, t2 = cn.world_state(c2, b2.taus[0], b2.P[0], b2.dP[0], np.sign(b2.taus[-1] - b2.taus[0]))
        assert np.allclose(x1, x2, atol=1e-10) and t1 @ t2 > 1 - 1e-10
        assert np.allclose(cn.chain_field(pieces), bs_field(pieces), atol=1e-8)
    assert done >= 5


def test_shooting_hits_a_nearby_field_and_keeps_junctions():
    rng = np.random.default_rng(1)
    loose = pl.Limits(0.0, 1e9, 1e9)
    done = 0
    for _ in range(8):
        spec, accs = two_piece_spec(rng)
        pieces = cn.rebuild(spec, accs)
        if pieces is None:
            continue
        target = cn.chain_field(pieces) + np.array([0.004, -0.003, 0.002])
        out = cn.shoot(spec, accs, target, loose)
        if out is None:
            continue
        done += 1
        assert np.allclose(bs_field(out), target, atol=1e-7)
        (c1, b1), (c2, b2) = out
        x1, _ = cn.world_state(c1, b1.taus[-1], b1.P[-1], b1.dP[-1], np.sign(b1.taus[-1] - b1.taus[0]))
        x2, _ = cn.world_state(c2, b2.taus[0], b2.P[0], b2.dP[0], np.sign(b2.taus[-1] - b2.taus[0]))
        assert np.allclose(x1, x2, atol=1e-10)
    assert done >= 4


def test_chained_planner_solves_and_verifies():
    import p1_chain as p1
    tgt = np.array([-0.08, -0.33, 0.10])
    pieces, st = p1.solve(tgt, seed=0, total_time=40.0)
    assert pieces is not None, st
    v = p1.verify(pieces, tgt, n=200)
    assert v["error_extrap"] < 1e-8 and v["start_gap"] < 1e-12
    assert v["max_curvature"] <= 10.0 and v["R_min"] >= 0.5
    assert all(g < 1e-10 for g in v["junction_gaps"])


def test_chain_clearance_agrees_with_all_pairs():
    """The cheap chain clearance test (tau window within a chart, all pairs
    across charts) against the all-pairs world-space test."""
    from coilflat.fair import fair_reasons
    import p4_clearance as p4
    rng = np.random.default_rng(3)
    clr = p4.make_clearance()
    n = 0
    for _ in range(12):
        spec, accs = two_piece_spec(rng)
        pieces = cn.rebuild(spec, accs)
        if pieces is None:
            continue
        n += 1
        cheap, _, _ = clr.pieces_ok(pieces)
        full = not (fair_reasons(cn.chain_points(pieces, per_interval=30)) & {"wire-loop", "wire-wire"})
        assert cheap == full
    assert n >= 6
