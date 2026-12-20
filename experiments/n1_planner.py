"""N1: tree planner on the loop + segment + lead task of M6.

Default target is the Phase 1 failure case: segment field (0.10, 0.15, 0.08)
after one circular turn, whose b_y opposes the field a segment produces by
simply continuing the loop.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import planner as pl  # noqa: E402
import m6_gluing as m6  # noqa: E402

K = 1.0


def whole_wire(br, n):
    loop = m6.loop_points(n)
    seg = br.wire(br.sample_taus(max(n // (len(br.taus) - 1), 2)), order=0)[:, :, 0]
    end = seg[-1]
    lead = end[None, :] * np.linspace(1.0, 6.0 / np.linalg.norm(end), 5)[:, None]
    return loop, seg, lead


def bs(points):
    return cf.segment_field(points[:-1], points[1:], K=K).sum(axis=0)


def verify(br, seg_target, n=4000):
    """Biot-Savart on a polyline of the whole wire at n and 2n points per edge."""
    target = m6.LOOP_FIELD + seg_target
    tot = []
    segf = []
    for m in (n, 2 * n):
        loop, seg, lead = whole_wire(br, m)
        segf.append(bs(seg))
        tot.append(bs(loop) + segf[-1] + bs(lead))
    out = {}
    out["total_error_n"] = float(np.linalg.norm(tot[0] - target))
    out["total_error_2n"] = float(np.linalg.norm(tot[1] - target))
    out["total_error_extrap"] = float(np.linalg.norm((4 * tot[1] - tot[0]) / 3 - target))
    out["segment_field_biot_savart"] = (4 * segf[1] - segf[0]) / 3
    out["segment_field_closed_form"] = br.field(K)
    loop, seg, _ = whole_wire(br, 2 * n)
    rd = br.wire(br.taus[:1], order=1)
    tan = rd[0, :, 1] / np.linalg.norm(rd[0, :, 1])
    out["junction_gap"] = float(np.linalg.norm(seg[0] - loop[-1]))
    out["junction_tangent_angle_deg"] = float(np.degrees(np.arccos(np.clip(tan @ m6.LOOP_TANGENT, -1, 1))))
    Rmin, Rmax, kmax = br.geometry_summary(per_interval=40)
    out["R_range"] = (float(Rmin), float(Rmax))
    out["max_curvature"] = float(kmax)
    out["length"] = br.axial_and_length(K)[1]
    out["length_bound"] = float(Rmin ** 2 * np.linalg.norm(seg_target) / K)
    return out


def solve(seg_target, seed=0, par=None, lim=None, total_time=30.0):
    rng = np.random.default_rng(seed)
    root = m6.junction_state()
    return pl.plan_restarts(root, np.asarray(seg_target, float), lim=lim, rng=rng, par=par, K=K,
                            total_time=total_time)


def main(seg_target=(0.10, 0.15, 0.08), seed=0):
    br, stats = solve(seg_target, seed)
    print("segment target:", seg_target)
    print("planner stats:", stats)
    if br is None:
        print("NOT SOLVED")
        return None, stats
    out = verify(br, np.asarray(seg_target, float))
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out, stats


if __name__ == "__main__":
    main()
