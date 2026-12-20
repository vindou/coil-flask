"""P1: the chained tree planner on the loop + segment + lead task of M6.

Default target: the Phase 1 failure case, segment field (0.10, 0.15, 0.08)
after the loop.  Every solved design is verified by Biot-Savart on a polyline
of the whole wire in world coordinates at two resolutions, and its bend limit
is checked at 200 samples per original knot interval inside the planner.

Usage: python3 experiments/p1_chain.py [n_seeds] [budget_seconds] [processes]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import chain as cn  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.charts import Chart  # noqa: E402
import m6_gluing as m6  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
K = 1.0
ZCHART = Chart([0, 0, 1])
XJ = m6.loop_points(1)[0]
TJ = m6.LOOP_TANGENT


def bs(points):
    return cf.segment_field(points[:-1], points[1:], K=K).sum(axis=0)


def verify(pieces, seg_target, n=400):
    """Biot-Savart on loop + chain + radial lead, at n and 2n points per knot interval."""
    goal = m6.LOOP_FIELD + seg_target
    tot, segf = [], []
    for m in (n, 2 * n):
        seg = cn.chain_points(pieces, per_interval=m)
        end = seg[-1]
        lead = end[None, :] * np.linspace(1.0, 6.0 / np.linalg.norm(end), 5)[:, None]
        segf.append(bs(seg))
        tot.append(bs(m6.loop_points(8 * m)) + segf[-1] + bs(lead))
    seg = cn.chain_points(pieces, per_interval=2 * n)
    tan = seg[1] - seg[0]
    tan /= np.linalg.norm(tan)
    geo = [b.geometry_summary(per_interval=200) for _, b in pieces]
    # junctions between consecutive pieces
    gaps, angles, ksteps = [], [], []
    for (c1, b1), (c2, b2) in zip(pieces[:-1], pieces[1:]):
        r1 = b1.wire(b1.taus[-1:], order=2)[0]
        r2 = b2.wire(b2.taus[:1], order=2)[0]
        t1 = c1.to_world(r1[:, 1]) * np.sign(b1.taus[-1] - b1.taus[0])
        t2 = c2.to_world(r2[:, 1]) * np.sign(b2.taus[-1] - b2.taus[0])
        gaps.append(float(np.linalg.norm(c1.to_world(r1[:, 0]) - c2.to_world(r2[:, 0]))))
        angles.append(float(np.degrees(np.arccos(np.clip(t1 @ t2 / np.linalg.norm(t1) / np.linalg.norm(t2), -1, 1)))))
        ksteps.append(float(abs(cf.wire_speed_curvature(r1[None])[1][0] - cf.wire_speed_curvature(r2[None])[1][0])))
    return dict(error_n=float(np.linalg.norm(tot[0] - goal)), error_2n=float(np.linalg.norm(tot[1] - goal)),
                error_extrap=float(np.linalg.norm((4 * tot[1] - tot[0]) / 3 - goal)),
                closed_form_vs_bs=float(np.linalg.norm(cn.chain_field(pieces, K) - (4 * segf[1] - segf[0]) / 3)),
                start_gap=float(np.linalg.norm(seg[0] - XJ)),
                start_angle=float(np.degrees(np.arccos(np.clip(tan @ TJ, -1, 1)))),
                R_min=float(min(g[0] for g in geo)), R_max=float(max(g[1] for g in geo)),
                max_curvature=float(max(g[2] for g in geo)), length=cn.chain_length(pieces, K),
                junction_gaps=gaps, junction_angles=angles, junction_curvature_steps=ksteps)


def geometry(pieces, per_interval=12):
    return [dict(axis=c.axis.tolist(), points=np.round(c.to_world(b.wire(b.sample_taus(per_interval), order=0)[:, :, 0]), 4).tolist())
            for c, b in pieces]


def solve(seg_target, seed=0, total_time=20.0, par=None, lim=None):
    rng = np.random.default_rng(seed)
    tau0, P0, dP0 = m6.junction_state()
    return cn.plan_chain_restarts(ZCHART, (tau0, P0, dP0, 1.0), np.asarray(seg_target, float), lim=lim, rng=rng,
                                  par=par, K=K, total_time=total_time)


def run_one(args):
    idx, target, budget, seed = args[:4]
    kw = args[4] if len(args) > 4 else {}
    target = np.asarray(target, float)
    par = cn.ChainParams(**kw) if kw else None
    pieces, st = solve(target, seed=seed, total_time=budget, par=par)
    rec = dict(idx=idx, target=target.tolist(), seed=seed, solved=pieces is not None,
               **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in st.items()})
    if pieces is not None:
        rec.update(verify(pieces, target))
        rec["geometry"] = geometry(pieces)
        rec["n_pieces"] = len(pieces)
    return rec


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    tgt = [0.10, 0.15, 0.08]
    out = {}
    from multiprocessing import Pool
    for name, kw in (("chained", {}), ("no switching", {"p_switch": 0.0})):
        jobs = [(s, tgt, budget, s, kw) for s in range(n)]
        with Pool(procs) as pool:
            recs = pool.map(run_one, jobs, chunksize=1)
        out[name] = recs
        s = [r for r in recs if r["solved"]]
        print(f"{name}: solved {len(s)} of {n} seeds in {budget:.0f} s each")
        for r in recs:
            if r["solved"]:
                print(f"  seed {r['seed']}: {r['seconds']:5.1f} s, {r['n_pieces']} pieces, length {r['length']:.2f}, "
                      f"max curvature {r['max_curvature']:.2f}, R {r['R_min']:.2f}-{r['R_max']:.2f}, "
                      f"field error raw {r['error_2n']:.1e} extrapolated {r['error_extrap']:.1e}, "
                      f"junction gaps {['%.0e' % g for g in r['junction_gaps']]} angles {['%.1e' % a for a in r['junction_angles']]}")
            else:
                print(f"  seed {r['seed']}: not solved; trees {r['trees']}, attempts {r['attempts']}, "
                      f"switches made {r['switches_made']}, best field distance {r['best_field_distance']:.3f}")
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "p1_chain.json"), "w"))


if __name__ == "__main__":
    main()
