import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))


def test_m7_layering():
    """Gradient bound on tau, and agreement of the three clearance tests."""
    import m6_gluing as m6
    import m7_selfint as m7
    assert m7.lipschitz_check(n=50000) <= 1.0
    cands = m7.candidates(m6.LOOP_FIELD + np.array([0.0, -0.17, -0.14]),
                          np.random.default_rng(100), max_tries=8, max_out=4)
    assert cands
    for sp in cands:
        g = m7.geometry(sp)
        full, _ = m7.self_full(g)
        win, _ = m7.self_window(g)
        assert full == win
        bad = m7.other_pieces(g)
        assert m7.lead_ok(g) == (not (bad & {"lead-segment", "lead-loop"}))
        if m7.lead_ok(g) and m7.rule(g):
            assert full and not bad        # the rule never accepts a bad design
