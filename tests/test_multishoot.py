"""P7: multiple shooting and shortening."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import p6_closed as p6  # noqa: E402
from coilflat import chain as cn  # noqa: E402
from coilflat import multishoot as ms  # noqa: E402


def _closed(seed=0):
    rng = np.random.default_rng(seed)
    task = p6.make_task(rng)
    for _ in range(30):
        out = p6.build_chain(task, rng, time_limit=8)
        if out is None:
            continue
        pieces = p6.shoot_multi(out[0], out[1], task, time_limit=5)
        if pieces is not None:
            return task, pieces
    raise AssertionError("no closed coil")


def test_problem_reproduces_a_finished_chain():
    task, pieces = _closed()
    pb = ms.Problem(pieces, task["target"], p6.LIM, close_to=(task["x0"], task["t0"]))
    assert pb.misfit < 1e-12                                  # planner output is exactly constant-P'' per edge
    assert np.linalg.norm(pb.conditions(pb.V, pb.E)) < 1e-7  # field, junctions and closure already hold
    assert abs(pb.length() - cn.chain_length(pieces, p6.K)) < 1e-7   # quadrature on subdivided edges


def test_shorten_keeps_field_closure_and_limits():
    task, pieces = _closed()
    info = {}
    sp = ms.shorten(pieces, task["target"], p6.LIM, close_to=(task["x0"], task["t0"]), length_weight=1.0,
                    time_limit=12.0, rounds=3, info=info)
    assert sp is not None and info["kept"] >= 1
    v0, v = p6.verify(pieces, task), p6.verify(sp, task)
    assert v["length"] < 0.97 * v0["length"]
    assert v["error_extrap"] < 1e-7 and v["closure_gap"] < 1e-8 and max(v["junction_gaps"]) < 1e-8
    assert v["max_curvature"] <= p6.LIM.kappa_max and v["R_min"] >= p6.LIM.R_min and v["R_max"] <= p6.LIM.R_max


def test_shorten_respects_accept():
    task, pieces = _closed()
    L0 = cn.chain_length(pieces, p6.K)
    calls = []

    def accept(pc):
        calls.append(1)
        return len(calls) == 1                                # accept the input, reject every change

    sp = ms.shorten(pieces, task["target"], p6.LIM, close_to=(task["x0"], task["t0"]), accept=accept, time_limit=10.0, rounds=2)
    assert sp is not None and abs(cn.chain_length(sp, p6.K) - L0) < 1e-6
