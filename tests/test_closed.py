"""P6: closure of a searched chain by multiple shooting."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import p6_closed as p6  # noqa: E402
from coilflat import chain as cn  # noqa: E402


def _chain(seed=0):
    rng = np.random.default_rng(seed)
    task = p6.make_task(rng)
    for _ in range(20):
        out = p6.build_chain(task, rng, time_limit=8)
        if out is not None:
            return task, rng, out
    raise AssertionError("no chain built")


def test_piece_evaluation_matches_rebuild():
    task, rng, (spec, accs, phi) = _chain()
    pieces = cn.rebuild(spec, accs)
    total = np.zeros(3)
    k = 0
    for (c, b), pc in zip(pieces, spec):
        x, t = cn.world_state(c, b.taus[0], b.P[0], b.dP[0], np.sign(b.taus[-1] - b.taus[0]))
        n = len(pc["dts"])
        e = p6._piece(c, x, t, pc["dts"], accs[k:k + n])
        k += n
        assert e is not None
        xe, te = cn.world_state(c, b.taus[-1], b.P[-1], b.dP[-1], np.sign(b.taus[-1] - b.taus[0]))
        assert np.allclose(e[1], xe, atol=1e-9) and np.allclose(e[2], te, atol=1e-9)
        total += e[3]
    assert np.allclose(total, cn.chain_field(pieces, p6.K), atol=1e-9)


def test_searched_chain_closes_and_verifies():
    task, rng, out = _chain()
    pieces = None
    for _ in range(6):
        spec, accs, phi = out
        start = p6.closure_residual(cn.rebuild(spec, accs), task)
        assert np.linalg.norm(start[3:6]) > 0.05          # the search does not hand over a closed chain
        pieces = p6.shoot_multi(spec, accs, task, time_limit=8)
        if pieces is not None:
            break
        out = None
        while out is None:
            out = p6.build_chain(task, rng, time_limit=8)
    assert pieces is not None
    v = p6.verify(pieces, task)
    assert v["error_extrap"] < 1e-7 and v["error_2n"] < 1e-4
    assert v["closure_gap"] < 1e-8 and v["closure_angle"] < 1e-3
    assert max(v["junction_gaps"]) < 1e-8
    assert v["max_curvature"] <= p6.LIM.kappa_max and v["R_min"] >= p6.LIM.R_min and v["R_max"] <= p6.LIM.R_max
    assert len(pieces) >= 4                                # no chart covers more than a quarter turn about A
