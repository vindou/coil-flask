"""N4: the tree planner with a chart chosen per target.

Same task as N2 (segment leaving the M6 loop at its junction, 120 targets).
The chart axis is taken along the target field, so that the wanted field is
axial in the chart, where N2 found reach to be largest; it is tilted towards
the junction when needed so the junction lies on the chart's side.  Restarts
cycle through tilts and through the original z-axis chart.  Either direction
of travel in tau is allowed, set by the loop's tangent in the chart.

Usage: python3 experiments/n4_multichart.py [processes] [n_targets]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.charts import Chart  # noqa: E402
import m6_gluing as m6  # noqa: E402

RES_DIR = os.path.join(os.path.dirname(__file__), "results")
K = 1.0
XJ = m6.loop_points(1)[0]
TJ = m6.LOOP_TANGENT


def chart_candidates(target):
    """Axes to try, in order."""
    xh = XJ / np.linalg.norm(XJ)
    th = target / np.linalg.norm(target)
    s = 1.0 if th @ xh >= 0 else -1.0
    axes = []
    for w in (0.0, 0.4, 0.8, 1.5):
        e = s * th + w * xh
        e /= np.linalg.norm(e)
        if e @ xh >= 0.25:
            axes.append(e)
    axes.append(np.array([0.0, 0.0, 1.0]))
    # the opposite sense of the target direction, tilted
    for w in (1.2, 2.0):
        e = -s * th + w * xh
        e /= np.linalg.norm(e)
        if e @ xh >= 0.25:
            axes.append(e)
    return axes


def world_wire(chart, br, n):
    return chart.to_world(br.wire(br.sample_taus(max(n // (len(br.taus) - 1), 2)), order=0)[:, :, 0])


def bs(points):
    return cf.segment_field(points[:-1], points[1:], K=K).sum(axis=0)


def verify(chart, br, target, n=2000):
    tot, segf = [], []
    for m in (n, 2 * n):
        loop = m6.loop_points(m)
        seg = world_wire(chart, br, m)
        end = seg[-1]
        lead = end[None, :] * np.linspace(1.0, 6.0 / np.linalg.norm(end), 5)[:, None]
        segf.append(bs(seg))
        tot.append(bs(loop) + segf[-1] + bs(lead))
    goal = m6.LOOP_FIELD + target
    seg = world_wire(chart, br, 2 * n)
    tan = seg[1] - seg[0]
    tan /= np.linalg.norm(tan)
    Rmin, Rmax, kmax = br.geometry_summary(per_interval=40)
    return dict(error_n=float(np.linalg.norm(tot[0] - goal)), error_2n=float(np.linalg.norm(tot[1] - goal)),
                error_extrap=float(np.linalg.norm((4 * tot[1] - tot[0]) / 3 - goal)),
                closed_form_vs_bs=float(np.linalg.norm(chart.field_to_world(br.field(K)) - (4 * segf[1] - segf[0]) / 3)),
                junction_gap=float(np.linalg.norm(seg[0] - XJ)),
                junction_angle=float(np.degrees(np.arccos(np.clip(tan @ TJ, -1, 1)))),
                R_min=float(Rmin), R_max=float(Rmax), max_curvature=float(kmax),
                length=br.axial_and_length(K)[1],
                length_bound=float(Rmin ** 2 * np.linalg.norm(target) / K))


def solve(target, seed=0, total_time=20.0, nodes_per_tree=1500, lim=None):
    target = np.asarray(target, float)
    rng = np.random.default_rng(seed)
    axes = chart_candidates(target)
    t0 = time.perf_counter()
    st_tot = dict(trees=0, nodes=0, attempts=0, best_field_distance=np.inf)
    k = 0
    while time.perf_counter() - t0 < total_time:
        chart = Chart(axes[k % len(axes)])
        k += 1
        tau0, P0, dP0, dirn, rate = chart.root(XJ, TJ)
        if rate < 0.02 or np.linalg.norm(P0) > 1.4:
            if k > 4 * len(axes):
                break
            continue
        par = pl.PlanParams(max_nodes=nodes_per_tree, time_limit=total_time - (time.perf_counter() - t0),
                            tau_max=max(1.6, 2.5 * tau0))
        br, st = pl.plan_tree((tau0, P0, dP0, dirn), chart.field_to_chart(target), lim=lim, rng=rng, par=par, K=K)
        st_tot["trees"] += 1
        st_tot["nodes"] += st["nodes"]
        st_tot["attempts"] += st["attempts"]
        st_tot["best_field_distance"] = min(st_tot["best_field_distance"], st["best_field_distance"])
        if br is not None:
            st_tot.update(seconds=time.perf_counter() - t0, chart_index=(k - 1) % len(axes),
                          direction=dirn, knots=len(br.taus))
            return chart, br, st_tot
    st_tot["seconds"] = time.perf_counter() - t0
    return None, None, st_tot


def run_one(args):
    idx, target, budget = args
    target = np.asarray(target)
    chart, br, st = solve(target, seed=3000 + idx, total_time=budget)
    rec = dict(idx=idx, target=target.tolist(), magnitude=float(np.linalg.norm(target)),
               solved=br is not None, **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in st.items()})
    if br is not None:
        rec.update(verify(chart, br, target))
        rec["axis"] = chart.axis.tolist()
        rec["points"] = np.round(world_wire(chart, br, 160), 5).tolist()
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n2 = json.load(open(os.path.join(RES_DIR, "n2_reach.json")))
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(n2["records"])
    jobs = [(r["idx"], r["target"], n2["budget"]) for r in n2["records"][:limit]]
    t0 = time.perf_counter()
    if procs > 1:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            recs = pool.map(run_one, jobs, chunksize=1)
    else:
        recs = [run_one(j) for j in jobs]
    with open(os.path.join(RES_DIR, "n4_multichart.json"), "w") as fh:
        json.dump(dict(budget=n2["budget"], records=recs), fh)
    s = [r for r in recs if r["solved"]]
    old = {r["idx"]: r["solved"] for r in n2["records"]}
    print(f"multi-chart: solved {len(s)}/{len(recs)} (single chart, N2: {sum(old[r['idx']] for r in recs)}); wall {time.perf_counter() - t0:.0f} s")
    if s:
        print(f"  time median {np.median([r['seconds'] for r in s]):.1f} s, 90th pct {np.quantile([r['seconds'] for r in s], 0.9):.1f} s")
        print(f"  length median {np.median([r['length'] for r in s]):.2f}; max curvature median {np.median([r['max_curvature'] for r in s]):.1f}, max {max(r['max_curvature'] for r in s):.1f}")
        print(f"  worst field error: raw {max(r['error_2n'] for r in s):.1e}, extrapolated {max(r['error_extrap'] for r in s):.1e}; "
              f"worst junction gap {max(r['junction_gap'] for r in s):.1e}, angle {max(r['junction_angle'] for r in s):.1e} deg")
        print(f"  chart used: {np.bincount([r['chart_index'] for r in s]).tolist()} (index into the candidate list); "
              f"tau decreasing in {sum(r['direction'] < 0 for r in s)}")
    mag = np.array([r["magnitude"] for r in recs])
    sol = np.array([r["solved"] for r in recs])
    for lo, hi in ((0.05, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 0.6)):
        m = (mag >= lo) & (mag < hi)
        print(f"  magnitude [{lo:.2f}, {hi:.2f}): {sol[m].sum()}/{m.sum()}")


if __name__ == "__main__":
    main()
