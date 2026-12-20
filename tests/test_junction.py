import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import coilflat as cf  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat import junction as jn  # noqa: E402
from coilflat.charts import Chart  # noqa: E402


def a_branch(rng):
    taus = 0.3 + np.cumsum(np.concatenate([[0.0], rng.uniform(0.04, 0.1, size=5)]))
    P = np.cumsum(0.08 * rng.normal(size=(6, 2)), axis=0) + np.array([0.6, 0.1])
    return pl.TauBranch(taus, P, np.gradient(P, taus, axis=0))


def test_junction_is_continuous_in_position_and_tangent():
    rng = np.random.default_rng(0)
    old = Chart([0, 0, 1])
    done = 0
    for _ in range(20):
        br = a_branch(rng)
        x, t, _ = jn.branch_end(old, br)
        ch, sc, root = jn.choose_chart(x, t, rng, avoid_axis=old.axis)
        if ch is None:
            continue
        done += 1
        assert sc > 0.05 and old.axis @ ch.axis <= 0.9
        dt, acc = jn.sample_step(root[0], root[3], rng)
        e = jn.edge_from_root(root, acc, dt)
        x2, _, _ = jn.branch_end(ch, pl.TauBranch(e.taus[::-1], e.P[::-1], e.dP[::-1]))   # start of the edge
        rd = e.wire(e.taus[:1], order=1)
        t2 = ch.to_world(rd[0, :, 1]) * np.sign(dt)
        t2 /= np.linalg.norm(t2)
        assert np.allclose(x2, x, atol=1e-10)
        assert t2 @ t > 1 - 1e-10
    assert done >= 15


def test_matched_control_continues_the_curvature():
    rng = np.random.default_rng(1)
    old = Chart([0, 0, 1])
    steps = []
    for _ in range(15):
        br = a_branch(rng)
        x, t, kb = jn.branch_end(old, br)
        ch, sc, root = jn.choose_chart(x, t, rng, avoid_axis=old.axis)
        if ch is None:
            continue
        acc = jn.matched_control(old, br, ch, root)
        e = jn.edge_from_root(root, acc, root[3] * root[0] * 0.1)
        ka = cf.wire_speed_curvature(e.wire(e.taus[:1], order=2))[1][0]
        steps.append(abs(ka - kb) / max(kb, 1e-9))
    assert len(steps) >= 10 and np.median(steps) < 0.05


def test_scored_chart_beats_a_merely_valid_one():
    rng = np.random.default_rng(2)
    old = Chart([0, 0, 1])
    better = total = 0
    for _ in range(30):
        br = a_branch(rng)
        x, t, _ = jn.branch_end(old, br)
        ch, sc, _ = jn.choose_chart(x, t, rng)
        rc, _ = jn.random_valid_chart(x, t, rng)
        if ch is None or rc is None:
            continue
        total += 1
        better += sc >= jn.chart_score(rc, x, t)
    assert total >= 20 and better == total
