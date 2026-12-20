"""P0: the junction primitive, measured on branch ends from planner trees.

Branch ends: random nodes of goal-free exploration trees in the z chart,
rooted at the junction of the M6 loop.  For each end, a continuation chart is
chosen three ways:
  scored   best of 48 random charts by the probe-fan score (junction.choose_chart)
  random   a random chart that is merely valid at the end point
  same     stay in the z chart (no junction; the reference)
and then tested by growing random continuations under the planner's growth
limits (distance >= 0.65, curvature <= 5):
  first    does at least one of 12 random first steps stay within the limits?
  walk     does at least one of 10 random 4-step walks survive?
  turn     does any surviving walk bring the wire back across the OLD chart's
           tau (impossible without changing chart)?
Also: curvature step across the junction with a random first control and with
the matched control, and the time to choose a chart.

Usage: python3 experiments/p0_junction.py [n_ends]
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
from coilflat import junction as jn  # noqa: E402
from coilflat.charts import Chart  # noqa: E402
import m6_gluing as m6  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
GROW = pl.Limits(R_min=0.65, R_max=8.0, kappa_max=5.0)
ZCHART = Chart([0, 0, 1])


def branch_ends(n, seed=0):
    """(branch, world x, tangent, curvature) for random tree nodes of depth >= 2."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        par = pl.PlanParams(greedy=0.0, field_rrt=0.6, max_nodes=800, max_attempts=0, time_limit=30.0, keep_tree=True)
        _, st = pl.plan_tree(m6.junction_state(), np.zeros(3), rng=rng, par=par)
        T = st["tree"]
        for i in rng.permutation(len(T["tau"]))[: max(20, n // 6)]:
            idx = []
            j = int(i)
            while j >= 0:
                idx.append(j)
                j = int(T["parent"][j])
            if len(idx) < 3:
                continue
            idx = idx[::-1]
            br = pl.TauBranch(T["tau"][idx], T["P"][idx], T["dP"][idx])
            x, t, k = jn.branch_end(ZCHART, br)
            out.append((br, x, t, k))
            if len(out) >= n:
                break
    return out


def old_tau(xw):
    return xw[:, 2] ** 2 / np.linalg.norm(xw, axis=1) ** 3


def trial(chart, root, br, x, rng, old_dir, matched=None):
    """Grow continuations from a root.  Returns dict of outcomes."""
    tau0, P0, dP0, dirn, rate = root
    res = dict(first=False, walk=False, turn=False, k_first=[], walk_pts=None)
    # first steps
    firsts = []
    for _ in range(12):
        dt, acc = jn.sample_step(tau0, dirn, rng)
        if tau0 + dt <= 0.02:
            continue
        e = jn.edge_from_root(root, acc, dt)
        if e.limits_ok(GROW):
            firsts.append(e)
            rd = e.wire(e.taus[:1], order=2)
            res["k_first"].append(float(cf.wire_speed_curvature(rd)[1][0]))
    res["first"] = bool(firsts)
    if matched is not None:
        for f in (0.1, 0.2, 0.3):
            e = jn.edge_from_root(root, matched, dirn * tau0 * f)
            if tau0 + dirn * tau0 * f > 0.02 and e.limits_ok(GROW):
                rd = e.wire(e.taus[:1], order=2)
                res["k_matched"] = float(cf.wire_speed_curvature(rd)[1][0])
                res["matched_ok"] = True
                break
        else:
            res["matched_ok"] = False
    # walks
    tau_j = old_tau(x[None, :])[0]
    for _ in range(10):
        taus, Ps, dPs = [tau0], [np.asarray(P0)], [np.asarray(dP0)]
        ok = True
        for _step in range(4):
            done = False
            for _try in range(8):
                dt, acc = jn.sample_step(taus[-1], dirn, rng)
                if taus[-1] + dt <= 0.02:
                    continue
                e = jn.edge_from_root((taus[-1], Ps[-1], dPs[-1]), acc, dt)
                if e.limits_ok(GROW):
                    taus.append(e.taus[1]); Ps.append(e.P[1]); dPs.append(e.dP[1])
                    done = True
                    break
            if not done:
                ok = False
                break
        if not ok:
            continue
        res["walk"] = True
        w = pl.TauBranch(taus, Ps, dPs)
        xw = chart.to_world(w.wire(w.sample_taus(10), order=0)[:, :, 0])
        back = (old_tau(xw) - tau_j) * old_dir
        if res["walk_pts"] is None:
            res["walk_pts"] = xw
        if xw[:, 2].min() > 0 and back.min() < -0.05 * tau_j:
            res["turn"] = True
            res["walk_pts"] = xw
            break
    return res


def main(n=300, seed=0):
    rng = np.random.default_rng(seed + 1)
    ends = branch_ends(n, seed)
    summary = {k: dict(found=0, first=0, walk=0, turn=0, kstep=[]) for k in ("scored", "random", "same")}
    scores, kmatch, matched_ok, t_choose = [], [], 0, 0.0
    fail = []
    examples = []
    per_end = []
    for br, x, t, kb in ends:
        old_dir = float(np.sign(br.taus[-1] - br.taus[0]))
        zaxis = np.array([0.0, 0.0, 1.0])
        t0 = time.perf_counter()
        ch, sc, root = jn.choose_chart(x, t, rng, avoid_axis=zaxis)
        t_choose += time.perf_counter() - t0
        scores.append(sc)
        opts = {"scored": (ch, root)}
        opts["random"] = jn.random_valid_chart(x, t, rng, avoid_axis=zaxis)
        opts["same"] = (ZCHART, (br.taus[-1], br.P[-1], br.dP[-1], old_dir, 1.0))
        row = dict(R=float(np.linalg.norm(x)), curvature=kb, score=sc)
        for name, (c, r) in opts.items():
            if c is None:
                continue
            S = summary[name]
            S["found"] += 1
            m = jn.matched_control(ZCHART, br, c, r) if name == "scored" else None
            out = trial(c, r, br, x, rng, old_dir, matched=m)
            S["first"] += out["first"]; S["walk"] += out["walk"]; S["turn"] += out["turn"]
            row[name] = [bool(out["first"]), bool(out["walk"]), bool(out["turn"])]
            S["kstep"] += [abs(k - kb) for k in out["k_first"]]
            if name == "scored":
                if out.get("matched_ok"):
                    matched_ok += 1
                    kmatch.append(abs(out["k_matched"] - kb))
                if not out["walk"]:
                    R = np.linalg.norm(x)
                    fail.append(dict(R=float(R), cos_z=float(x[2] / R), curvature_before=kb, score=sc,
                                     radial=float(abs(x @ t) / R)))
                if out["turn"] and len(examples) < 6:
                    old_pts = br.wire(br.sample_taus(10), order=0)[:, :, 0]
                    examples.append(dict(old=np.round(old_pts, 4).tolist(), new=np.round(out["walk_pts"], 4).tolist(),
                                         axis=c.axis.tolist(), score=sc))
        per_end.append(row)
    N = len(ends)
    rec = dict(n=N, choose_ms=1e3 * t_choose / N, score_median=float(np.median(scores)),
               score_quantiles=[float(np.quantile(scores, q)) for q in (0.1, 0.5, 0.9)],
               matched_ok=matched_ok, kstep_matched_median=float(np.median(kmatch)) if kmatch else None,
               kstep_matched_p90=float(np.quantile(kmatch, 0.9)) if kmatch else None,
               methods={k: dict(found=v["found"], first=v["first"], walk=v["walk"], turn=v["turn"],
                                kstep_median=float(np.median(v["kstep"])) if v["kstep"] else None)
                        for k, v in summary.items()},
               failures=fail, examples=examples, per_end=per_end)
    os.makedirs(RES, exist_ok=True)
    json.dump(rec, open(os.path.join(RES, "p0_junction.json"), "w"))
    print(f"{N} branch ends; choosing a chart takes {rec['choose_ms']:.1f} ms; score 10/50/90th pct {np.round(rec['score_quantiles'], 2)}")
    for k, v in rec["methods"].items():
        print(f"  {k:7s}: chart found {v['found']}, a first step {v['first']}, a 4-step walk {v['walk']}, "
              f"turned back across the old tau {v['turn']}; curvature step with random control, median {v['kstep_median']}")
    print(f"  matched control usable on {matched_ok} of {N}; curvature step median {rec['kstep_matched_median']}, 90th pct {rec['kstep_matched_p90']}")
    if fail:
        f = fail
        print(f"  scored-chart failures (no 4-step walk): {len(f)}; median R {np.median([a['R'] for a in f]):.2f}, "
              f"median curvature before {np.median([a['curvature_before'] for a in f]):.2f}, median score {np.median([a['score'] for a in f]):.2f}")
    R = np.array([r["R"] for r in per_end])
    for lo, hi in ((0.0, 0.8), (0.8, 1.2), (1.2, 9.0)):
        m = (R >= lo) & (R < hi)
        if m.any():
            line = f"  ends with distance from A in [{lo}, {hi}): {int(m.sum())};"
            for k in ("scored", "random", "same"):
                w = [r[k][1] for r, mm in zip(per_end, m) if mm and k in r]
                tb = [r[k][2] for r, mm in zip(per_end, m) if mm and k in r]
                line += f" {k} walk {np.mean(w):.2f} turn {np.mean(tb):.2f};"
            print(line)
    return rec


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
