"""Visualisation tooling for the coil planner experiments.

    python3 experiments/viz.py export    # viz/data.json for the interactive page (viz/index.html)
    python3 experiments/viz.py figures   # PNG figures in experiments/figures/
    python3 experiments/viz.py all

`export` gathers the result files in experiments/results/, the wire geometry of
solved designs, and the milestone tables of PROGRESS.md.  Baseline geometry is
regenerated (the baselines are seeded) and cached in
experiments/results/viz_geometry.json.
"""
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
VIZ = os.path.join(ROOT, "viz")

METHODS = [
    ("tau", "Tau-gauge tree, one chart", "n2_reach.json"),
    ("seg", "Straight-segment tree", "n3_A.json"),
    ("grad", "Gradient spline optimisation", "n3_B.json"),
    ("multi", "Tau-gauge tree, chart per target", "n4_multichart.json"),
    ("clear", "Tau-gauge tree with clearance", "n5_clearance.json"),
    ("noswitch", "New planner, one chart", "p2_noswitch.json"),
    ("chain", "New planner, chained charts", "p2_chain.json"),
]
BANDS = [(0.05, 0.15), (0.15, 0.30), (0.30, 0.45), (0.45, 0.60)]


def load(name):
    path = os.path.join(RES, name)
    return json.load(open(path)) if os.path.exists(path) else None


def rnd(a, k=4):
    return np.round(np.asarray(a, float), k).tolist()


def tau_points(rec, n=140):
    from coilflat import planner as pl
    br = pl.TauBranch(rec["taus"], rec["P"], rec["dP"])
    return br.wire(br.sample_taus(max(n // (len(br.taus) - 1), 2)), order=0)[:, :, 0]


def resample(pts, n=120):
    pts = np.asarray(pts, float)
    if len(pts) <= n:
        return pts
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, pts[:, c]) for c in range(3)], axis=1)


def baseline_geometry(idxs_B, procs=4):
    """Polyline points of the baseline designs.  A for every target, B for a subset."""
    cache = os.path.join(RES, "viz_geometry.json")
    geo = json.load(open(cache)) if os.path.exists(cache) else {"seg": {}, "grad": {}}
    import n3_baselines as n3
    from multiprocessing import Pool
    n2 = load("n2_reach.json")
    budget = n2["budget"]
    todo_A = [(r["idx"], r["target"], budget, True) for r in n2["records"] if str(r["idx"]) not in geo["seg"]]
    todo_B = [(r["idx"], r["target"], budget, True) for r in n2["records"]
              if r["idx"] in idxs_B and str(r["idx"]) not in geo["grad"]]
    if todo_A or todo_B:
        with Pool(procs) as pool:
            for key, fn, todo in (("seg", n3.run_A, todo_A), ("grad", n3.run_B, todo_B)):
                for rec in pool.map(fn, todo, chunksize=1):
                    geo[key][str(rec["idx"])] = dict(
                        solved=rec["solved"], points=rnd(resample(rec["points"])) if rec["solved"] else None,
                        length=rec.get("length"), max_curvature=rec.get("max_curvature"),
                        R_min=rec.get("R_min"), seconds=rec["seconds"], error=rec.get("error"))
        json.dump(geo, open(cache, "w"))
    return geo


def copper_rows():
    """N6: final lengths on the arc problems, by method."""
    d, b = load("n6_copper.json"), load("n6_baselines.json")
    if not d:
        return None
    rows = []
    for ang in (0.2, 0.4):
        recs = [r for r in d["records"] if r["kind"] == "arc" and abs(r["arc_length"] - 2 * ang) < 1e-9]
        for floor, coast in ((0.5, False), (0.5, True), (1.6, False), (1.6, True)):
            g = [r for r in recs if r["floor"] == floor and r["coast"] == coast]
            if not g:
                continue
            L = [min((h["length"] for h in r["history"] if h["solved"]), default=None) for r in g]
            first = [next((h["length"] for h in r["history"] if h["solved"]), None) for r in g]
            rounds = [sum(1 for h in r["history"] if h["solved"]) for r in g]
            rows.append(dict(angle=ang, arc_length=2 * ang,
                             method=f"Tau-gauge tree, shrinking bound, floor {floor}" + (", coasting controls" if coast else ""),
                             lengths=L, first=first, rounds=rounds))
        for r in (b or []):
            if abs(r["angle"] - ang) < 1e-9:
                rows.append(dict(angle=ang, arc_length=r["arc_length"], method=r["method"] + ", floor 0.5",
                                 lengths=r["lengths"], first=r["lengths"], rounds=[1] * len(r["lengths"])))
    return rows


def junction_summary():
    """P0: junction primitive outcomes (per-end rows dropped to keep the file small)."""
    d = load("p0_junction.json")
    if not d:
        return None
    R = np.array([r["R"] for r in d["per_end"]])
    bands = []
    for lo, hi in ((0.0, 0.8), (0.8, 1.2), (1.2, 9.0)):
        m = (R >= lo) & (R < hi)
        row = dict(lo=lo, hi=hi, n=int(m.sum()))
        for k in ("scored", "random", "same"):
            g = [r[k] for r, mm in zip(d["per_end"], m) if mm and k in r]
            row[k] = dict(walk=float(np.mean([x[1] for x in g])) if g else None,
                          turn=float(np.mean([x[2] for x in g])) if g else None)
        bands.append(row)
    return dict(n=d["n"], choose_ms=d["choose_ms"], methods=d["methods"], bands=bands,
                matched_ok=d["matched_ok"], kstep_matched_median=d["kstep_matched_median"],
                examples=d["examples"][:4])


def chain_designs():
    """P1: chained designs on the Phase 1 failure case, by seed, with and without switching."""
    d = load("p1_chain.json")
    if not d:
        return None
    out = dict(summary={k: dict(solved=sum(r["solved"] for r in v), total=len(v)) for k, v in d.items()}, designs=[])
    for name, recs in d.items():
        for r in recs:
            if not r["solved"]:
                continue
            out["designs"].append(dict(
                label=f"{name}, seed {r['seed']}", variant=name, target=r["target"], seconds=round(r["seconds"], 1),
                length=round(r["length"], 3), kmax=round(r["max_curvature"], 2), rmin=round(r["R_min"], 3),
                rmax=round(r["R_max"], 3), err=float("%.1e" % r["error_extrap"]), n_pieces=r["n_pieces"],
                pieces=[dict(axis=rnd(g["axis"]), points=g["points"]) for g in r["geometry"]]))
    d2 = load("p2_chain.json")
    if d2:
        multi = [r for r in d2["records"] if r["solved"] and r["n_pieces"] > 1]
        multi.sort(key=lambda r: -r["target"][1])          # most opposed to the loop first
        for r in multi[:16]:
            out["designs"].append(dict(
                label=f"target {r['idx']} ({r['target'][0]:.2f}, {r['target'][1]:.2f}, {r['target'][2]:.2f})", variant="reach",
                target=r["target"], seconds=round(r["seconds"], 1), length=round(r["length"], 3),
                kmax=round(r["max_curvature"], 2), rmin=round(r["R_min"], 3), rmax=round(r["R_max"], 3),
                err=float("%.1e" % r["error_extrap"]), n_pieces=r["n_pieces"],
                pieces=[dict(axis=rnd(g["axis"]), points=g["points"]) for g in r["geometry"]]))
    d3 = load("q2_steer.json")
    if d3 and d3.get("steer+shoot"):
        s = [r for r in d3["steer+shoot"] if r["solved"]]
        s.sort(key=lambda r: -r["target"][1])
        for r in s[:12]:
            out["designs"].append(dict(
                label=f"with steering, target {r['idx']} ({r['target'][0]:.2f}, {r['target'][1]:.2f}, {r['target'][2]:.2f})",
                variant="steer", target=r["target"], seconds=round(r["seconds"], 2), length=round(r["length"], 3),
                kmax=round(r["max_curvature"], 2), rmin=round(r["R_min"], 3), rmax=round(r["R_max"], 3),
                err=float("%.1e" % r["error_extrap"]), n_pieces=r["n_pieces"],
                pieces=[dict(axis=rnd(g["axis"]), points=g["points"]) for g in r["geometry"]]))
    d4 = load("q4_certify.json")
    if d4 and d4.get("chained"):
        s = [r for r in d4["chained"] if r.get("filleted", {}).get("certified")]
        s.sort(key=lambda r: -r["bend"]["relative"])
        for r in s[:10]:
            f = r["filleted"]
            out["designs"].append(dict(
                label=f"with a bent lead, target {r['idx']} (last colour: the bend)", variant="bend", target=r["target"], seconds=None,
                length=round(f["length"], 3), kmax=round(f["kappa_bound"], 2), rmin=None, rmax=None,
                err=float("%.1e" % f["error_extrap"]), n_pieces=len(f["geometry"]),
                pieces=[dict(axis=rnd(g["axis"]), points=g["points"]) for g in f["geometry"]] + [dict(axis=[0, 0, 0], points=f["bend_points"])]))
    return out


def closed_search():
    """P6: closed coils found by search and closed by multiple shooting."""
    d = load("p6_closed.json")
    if not d:
        return None
    R = d["records"]
    s = [r for r in R if r["solved"]]
    med = lambda k: round(float(np.median([r[k] for r in s])), 3) if s else None
    out = dict(solved=len(s), total=len(R), budget=d["budget"], median_seconds=med("seconds"), median_pieces=med("n_pieces"),
               median_kmax=med("max_curvature"), min_self_distance=round(min(r["min_self_distance"] for r in s), 3) if s else None,
               median_length_ratio=round(float(np.median([r["length"] / r["circle_length"] for r in s])), 2) if s else None,
               max_length_ratio=round(float(max(r["length"] / r["circle_length"] for r in s)), 2) if s else None,
               worst_error=float("%.1e" % max(r["error_extrap"] for r in s)) if s else None,
               worst_gap=float("%.1e" % max(r["closure_gap"] for r in s)) if s else None, designs=[])
    for r in s[:14]:
        out["designs"].append(dict(
            label=f"task {r['idx']}", target=rnd(r["target"]), start=rnd(r["start"][0]), radius=round(r["radius"], 3),
            seconds=round(r["seconds"], 1), length=round(r["length"], 3), circle=round(r["circle_length"], 3),
            kmax=round(r["max_curvature"], 2), rmin=round(r["R_min"], 3), rmax=round(r["R_max"], 3),
            err=float("%.1e" % r["error_extrap"]), gap=float("%.1e" % r["closure_gap"]), n_pieces=r["n_pieces"],
            start_gaps=[round(v, 3) for v in r["start_gaps"]],
            before=[rnd(g["points"]) for g in r["start_geometry"]],
            pieces=[dict(axis=rnd(g["axis"]), points=g["points"]) for g in r["geometry"]]))
    return out


def length_results():
    """P7: shortening of closed coils, open chained designs and the arc problems."""
    d = load("p7_length.json")
    if not d:
        return None
    out = dict(shorten_seconds=d.get("shorten_seconds"))
    med = lambda v: round(float(np.median(v)), 3) if len(v) else None
    C = [r for r in d.get("closed", []) if r.get("shortened")]
    if C:
        out["closed"] = dict(
            planned=sum(r["solved"] for r in d["closed"]), total=len(d["closed"]), shortened=len(C),
            ratio_before=med([r["before"]["length"] / r["circle_length"] for r in C]),
            ratio_after=med([r["after"]["length"] / r["circle_length"] for r in C]),
            bound_ratio_after=med([r["after"]["length"] / r["length_bound"] for r in C]),
            worst_error=float("%.1e" % max(r["after"]["error_extrap"] for r in C)),
            worst_gap=float("%.1e" % max(r["after"]["closure_gap"] for r in C)),
            max_kmax=round(max(r["after"]["max_curvature"] for r in C), 2),
            rows=[dict(idx=r["idx"], before=round(r["before"]["length"], 3), after=round(r["after"]["length"], 3),
                       circle=round(r["circle_length"], 3)) for r in C])
        out["designs"] = [dict(
            label=f"closed coil, task {r['idx']}", kind="closed", target=rnd(r["target"]), start=rnd(r["start"][0]),
            radius=round(r["radius"], 3), before_length=round(r["before"]["length"], 3), length=round(r["after"]["length"], 3),
            reference=round(r["circle_length"], 3), kmax=round(r["after"]["max_curvature"], 2),
            rmin=round(r["after"]["R_min"], 3), rmax=round(max(r["after"]["R_max"], r["before"]["R_max"]), 3),
            err=float("%.1e" % r["after"]["error_extrap"]), n_pieces=r["n_pieces"],
            before=[rnd(g["points"]) for g in r["geometry_before"]],
            pieces=[dict(axis=rnd(g["axis"]), points=g["points"]) for g in r["geometry"]]) for r in C[:10]]
    O = [r for r in d.get("open", []) if r.get("shortened")]
    if O:
        grad = {r["idx"]: r for r in (load("p3_gradient.json") or {}).get("records", []) if r["solved"]}
        both = [r for r in O if r["idx"] in grad]
        out["open"] = dict(
            planned=sum(r["solved"] for r in d["open"]), total=len(d["open"]), shortened=len(O),
            still_fair=sum(bool(r["after"]["fair"]) for r in O),
            before=med([r["before"]["length"] for r in O]), after=med([r["after"]["length"] for r in O]),
            gain=med([1 - r["after"]["length"] / r["before"]["length"] for r in O]),
            bound_ratio_before=med([r["before"]["length"] / r["length_bound"] for r in O]),
            bound_ratio_after=med([r["after"]["length"] / r["length_bound"] for r in O]),
            common=len(both), common_before=med([r["before"]["length"] for r in both]),
            common_after=med([r["after"]["length"] for r in both]), common_gradient=med([grad[r["idx"]]["length"] for r in both]),
            shorter_than_gradient=sum(r["after"]["length"] < grad[r["idx"]]["length"] for r in both),
            worst_error=float("%.1e" % max(r["after"]["error_extrap"] for r in O)),
            rows=[dict(idx=r["idx"], before=round(r["before"]["length"], 3), after=round(r["after"]["length"], 3),
                       bound=round(r["length_bound"], 4), gradient=round(grad[r["idx"]]["length"], 3) if r["idx"] in grad else None)
                  for r in O])
        O2 = sorted(O, key=lambda r: r["after"]["length"] / r["before"]["length"])
        out.setdefault("designs", [])
        out["designs"] += [dict(
            label=f"open design, target {r['idx']}", kind="open", target=rnd(r["target"]),
            before_length=round(r["before"]["length"], 3), length=round(r["after"]["length"], 3),
            reference=round(grad[r["idx"]]["length"], 3) if r["idx"] in grad else None, kmax=round(r["after"]["max_curvature"], 2),
            rmin=round(r["after"]["R_min"], 3), rmax=round(max(r["after"]["R_max"], 2.2), 3),
            err=float("%.1e" % r["after"]["error_extrap"]), n_pieces=r["n_pieces"],
            before=[rnd(g["points"]) for g in r["geometry_before"]],
            pieces=[dict(axis=rnd(g["axis"]), points=g["points"]) for g in r["geometry"]]) for r in O2[:10]]
    A = d.get("arcs", [])
    if A:
        base = load("n6_baselines.json") or []
        n6 = (load("n6_copper.json") or {}).get("records", [])
        rows = []
        for ang in (0.2, 0.4):
            for floor in (1.6, 0.5):
                g = [r for r in A if r["angle"] == ang and r["floor"] == floor]
                s = [r for r in g if r.get("shortened")]
                old = [r["length"] for r in n6 if r["kind"] == "arc" and r["name"].endswith(str(ang)) and r["floor"] == floor and r.get("length")]
                rows.append(dict(angle=ang, floor=floor, arc=round(g[0]["arc_length"], 3), bound=round(g[0]["length_bound"], 3),
                                 solved=len(s), total=len(g), before=[round(r["before"]["length"], 3) for r in s],
                                 after=[round(r["after"]["length"], 3) for r in s], phase2=[round(v, 3) for v in old],
                                 segments=next(([round(v, 3) for v in b["lengths"] if v] for b in base if b["angle"] == ang and b["method"].startswith("Straight")), []),
                                 gradient=next(([round(v, 3) for v in b["lengths"] if v] for b in base if b["angle"] == ang and b["method"].startswith("Gradient")), [])))
        out["arcs"] = rows
    return out


def steer_results():
    """Q1: linear steering characterisation."""
    d = load("q1_steer.json")
    if not d:
        return None
    return dict(n=d["n_truth"], offsets=d["offsets"], summary=d["summary"], examples=d["examples"][:24])


def joint_results():
    """R1 (and R2 when present): fixed-end steering, sequential against joint."""
    d = load("r1_joint.json")
    if not d:
        return None
    names = {"sequential": "Two-stage solve (Phase 4)", "joint": "Joint solve (one quadratic equation)"}
    rows = [dict(name=names.get(r["method"], r["method"]), fixed_end=r["fixed_end"], ok=r["ok"], kmax=r["kmax"], ms=r["ms"]) for r in d["certified"]]
    v, ref = load("r2_variants.json"), load("r2_reference.json")
    if v:
        nm = {"geometric weight, 3 rounds, 8 knots": "Joint, weight toward physical curvature, 3 rounds",
              "geometric and peak weight, any of 6 rounds, 16 knots": "Joint, curvature and peak weight, any of 6 rounds",
              "joint, 8 knots, best of up to 13 charts": "Joint, best of up to 13 charts",
              "geometric and peak weight, any of 6 rounds, 16 knots, best of up to 13 charts": "Joint, curvature and peak weight, best of up to 13 charts",
              "joint, 16 knots": "Joint, 16 knots", "joint, 8 knots, tau^4 weight": "Joint, tau^4 weight"}
        rows += [dict(name=nm[r["method"]], fixed_end=True, ok=r["ok"], kmax=r["kmax"], ms=r["ms"]) for r in v["certified"] if r["method"] in nm]
    if ref:
        rows.append(dict(name="Reference: slow general optimiser, same chart (any certified curve found)", fixed_end=True, reference=True,
                         ok={str(o): float(np.mean([r["feasible"] for r in ref["rows"] if r["offset"] == o])) for o in d["offsets"]},
                         kmax={str(o): None for o in d["offsets"]}, ms=float(np.median([r["seconds"] for r in ref["rows"] if r["offset"] > 0]) * 1e3)))
    return dict(n=d["n"], offsets=d["offsets"], rows=rows, review=d["review"], cost_ratio=d["cost_ratio"], only=d["only"],
                worst_biot_savart=d["worst_biot_savart"], examples=d["examples"][:12])


def planner_steering():
    """R3: steering variants inside the planner, and closing a coil by steering."""
    p, c = load("r3_planner.json"), load("r3_closed.json")
    if not p:
        return None
    names = {"two-stage": "Two-stage finishing edge (Phase 4)", "joint": "Joint finishing edge",
             "reweighted": "Joint with curvature-weighted rounds",
             "reweighted+edges": "The same, plus free-end steering edges in the tree",
             "reweighted+state edges": "The same, plus steering onto sampled states in the tree"}
    rows = []
    for k, nm in names.items():
        if k not in p:
            continue
        v = p[k]
        s_ = [r for r in v if r["solved"]]
        rows.append(dict(name=nm, total=len(v), solved=len(s_), certified=sum(bool(r.get("certified")) for r in s_),
                         root=sum(r["finished_by"] == "steer-root" for r in s_), seconds=float(np.median([r["seconds"] for r in s_])),
                         mean_seconds=float(np.mean([r["seconds"] for r in v])), length=float(np.median([r["length"] for r in s_])),
                         edges_made=sum(r["steer_edges_made"] for r in v), edges_tried=sum(r["steer_edges_tried"] for r in v)))
    out = dict(rows=rows)
    if c and "ring_summary" in c:
        out["ring"] = c["ring_summary"]
        out["tail"] = c.get("summary")
        out["ring_designs"] = [dict(label=f"task {r['idx']}", pieces=[g["points"] for g in r["geometry"]], length=round(r["length"], 2),
                                    circle=round(r["circle_length"], 2), kmax=round(r["max_curvature"], 2), attempts=r["attempts"])
                               for r in c["ring_records"] if r["closed"]][:6]
    return out


def lead_results():
    """R4: the lead inside the plan (radial end; prescribed terminal)."""
    d, q = load("r4_lead.json"), load("q4_certify.json")
    if not d:
        return None
    names = {"chained": "Chained planner (steering finish)", "gradient": "Gradient spline optimisation"}
    kinds = {"radial": "Radial end, anywhere", "terminal": "Prescribed terminal"}
    rows, designs = [], []
    for kind in kinds:
        for m in names:
            v = d.get(f"{m} {kind}")
            if not v:
                continue
            s_ = [r for r in v if r["solved"]]
            c_ = [r for r in s_ if r["certified"]]
            rows.append(dict(kind=kinds[kind], method=names[m], total=len(v), solved=len(s_), certified=len(c_),
                             seconds=float(np.median([r["seconds"] for r in s_])) if s_ else None,
                             length=float(np.median([r["length"] for r in s_])) if s_ else None,
                             worst_error=float(max(r["error_extrap"] for r in s_)) if s_ else None))
            for r in c_[:3]:
                pts = r.get("points") or [p for g in r["geometry"] for p in g["points"]]
                designs.append(dict(kind=kinds[kind], method=names[m], idx=r["idx"], points=rnd(pts), end=r["end"], length=round(r["length"], 2)))
    out = dict(rows=rows, designs=designs)
    if q:
        out["phase4"] = {k: sum(1 for r in q[k] if r.get("filleted", {}).get("certified")) for k in ("chained", "gradient") if k in q}
    return out


def routing_results():
    """R5: routing benchmark."""
    d = load("r5_routing.json")
    if not d:
        return None
    names = {"chained": "Chained planner", "gradient": "Gradient spline optimisation"}
    kinds = {"exit": "Exit anywhere outside", "terminal": "Fixed terminal"}
    levels = {1: "three wide holes", 2: "three narrow holes", 3: "one narrow hole, far side", 4: "one narrow hole behind a wall"}
    key = lambda r: (r["kind"], r["level"], r["idx"])
    cert = {m: {key(r) for r in v if r.get("certified")} for m, v in d.items()}
    rows = []
    for kind in kinds:
        for lv in levels:
            row = dict(kind=kinds[kind], level=lv, env=levels[lv])
            anyone = set()
            for m in names:
                g = [r for r in d.get(m, []) if r["kind"] == kind and r["level"] == lv]
                c = [r for r in g if r.get("certified")]
                row[m] = dict(total=len(g), certified=len(c), found=sum(r["solved"] for r in g),
                              seconds=float(np.median([r["seconds"] for r in c])) if c else None,
                              length=float(np.median([r["length"] for r in c])) if c else None)
                anyone |= {key(r) for r in c}
            row["any"] = len(anyone)
            rows.append(row)
    designs = []
    for m in names:
        for r in d.get(m, []):
            if r.get("certified") and len(designs) < 8 and not any(x["method"] == names[m] and x["level"] == r["level"] and x["kind"] == kinds[r["kind"]] for x in designs):
                designs.append(dict(method=names[m], kind=kinds[r["kind"]], level=r["level"], idx=r["idx"], points=rnd(r["points"]), env=r["env"],
                                    end=r["end"], length=round(r["length"], 2)))
    return dict(rows=rows, designs=designs, shell=[2.25, 2.45])


def init_results():
    """R6: steering designs as the gradient method's start."""
    d, q, r5 = load("r6_init.json"), load("q3_length.json"), load("r5_routing.json")
    if not d:
        return None
    out = {}
    med = lambda v: float(np.median(v)) if len(v) else None
    if "A" in d and q:
        g = {r["idx"]: r for r in q["gradient"]}
        rows = [(r, g[r["idx"]]) for r in d["A"] if r.get("gradient_from_planner") and r.get("planner_shortened") and g[r["idx"]].get("after")]
        out["A"] = dict(n=len(rows), bars=[
            dict(name="Planner, as planned", length=med([r["plan"]["length"] for r, _ in rows])),
            dict(name="Planner, own shortener", length=med([r["planner_shortened"]["length"] for r, _ in rows])),
            dict(name="Gradient shortener from the planner's design", length=med([r["gradient_from_planner"]["length"] for r, _ in rows])),
            dict(name="Gradient shortener from its own start", length=med([x["after"]["length"] for _, x in rows]))],
            from_planner_shorter_than_own=sum(r["gradient_from_planner"]["length"] < x["after"]["length"] for r, x in rows),
            from_planner_shorter_than_planner=sum(r["gradient_from_planner"]["length"] < r["planner_shortened"]["length"] for r, _ in rows),
            pairs=[[round(r["planner_shortened"]["length"], 3), round(r["gradient_from_planner"]["length"], 3), round(x["after"]["length"], 3)] for r, x in rows])
    if "B" in d:
        rows = [r for r in d["B"] if r.get("gradient_from_planner") and r.get("gradient_own_shortened") and r.get("planner_shortened")]
        out["B"] = dict(n=len(rows), total=len(d["B"]), bars=[
            dict(name="Planner, as planned", length=med([r["plan"]["length"] for r in rows])),
            dict(name="Planner, own shortener", length=med([r["planner_shortened"]["length"] for r in rows])),
            dict(name="Gradient shortener from the planner's design", length=med([r["gradient_from_planner"]["length"] for r in rows])),
            dict(name="Gradient shortener from its own start", length=med([r["gradient_own_shortened"]["length"] for r in rows]))])
    if "C" in d and r5:
        key = lambda r: (r["kind"], r["level"], r["idx"])
        base = {key(r) for r in r5["gradient"] if r.get("certified")}
        new = {key(r) for r in d["C"] if r.get("certified")}
        rows = []
        for kind in ("exit", "terminal"):
            for lv in (1, 2, 3, 4):
                b = {k for k in base if k[0] == kind and k[1] == lv}
                c = {k for k in new if k[0] == kind and k[1] == lv}
                rows.append(dict(kind=kind, level=lv, random=len(b), steering=len(c), new=len(c - b), either=len(b | c)))
        out["C"] = dict(rows=rows, random=len(base), steering=len(new), either=len(base | new))
    return out


def length_fair():
    """Q3: both methods shortened by the same procedure."""
    d = load("q3_length.json")
    if not d or "chained" not in d:
        return None
    C = {r["idx"]: r for r in d["chained"] if r.get("shortened")}
    out = dict(chained_planned=sum(r["solved"] for r in d["chained"]), chained_shortened=len(C), rows=[], arcs=d.get("arcs"))
    for key in ("gradient", "gradient_strong"):
        if key not in d:
            continue
        G = {r["idx"]: r for r in d[key] if r.get("shortened")}
        k = sorted(set(G) & set(C))
        ga = np.array([G[i]["after"]["length"] for i in k]); ca = np.array([C[i]["after"]["length"] for i in k])
        gb = np.array([G[i]["before"]["length"] for i in k]); cb = np.array([C[i]["before"]["length"] for i in k])
        out["rows"].append(dict(
            key=key, planned=sum(r["solved"] for r in d[key]), shortened=len(G), common=len(k),
            gradient_before=round(float(np.median(gb)), 2), gradient_after=round(float(np.median(ga)), 2),
            chained_before=round(float(np.median(cb)), 2), chained_after=round(float(np.median(ca)), 2),
            chained_shorter=int((ca < ga).sum()), chained_shorter_5=int((ca < 0.95 * ga).sum()),
            gradient_shorter_5=int((ga < 0.95 * ca).sum()), ratio=round(float(np.median(ca / ga)), 3),
            seconds=round(float(np.median([G[i]["seconds_shorten"] for i in k])), 1),
            points=[dict(idx=i, g=round(float(a), 3), c=round(float(b), 3)) for i, a, b in zip(k, ga, ca)]))
    return out


def certify_results():
    """Q4: certified checks and the lead's bend."""
    d = load("q4_certify.json")
    if not d:
        return None
    out = dict(methods=[])
    for key, name in (("chained", "Chained planner with steering"), ("gradient", "Gradient spline optimisation")):
        R = d.get(key)
        if not R:
            continue
        s = [r for r in R if r.get("planned")]
        row = dict(key=key, name=name, solved=sum(r["solved"] for r in R), designs=len(s), stages=[])
        for st, label in (("planned", "As planned, kinked lead"), ("shortened", "Shortened, kinked lead"), ("filleted", "Re-solved with a bent lead")):
            g = [r[st] for r in s if r.get(st)]
            c = [x for x in g if "certified" in x]
            row["stages"].append(dict(
                stage=st, label=label, attempted=len(g), checked=len(c), certified=sum(x["certified"] for x in c),
                limits_fail=sum(x["limits"] == "fail" for x in c), limits_undecided=sum(x["limits"] == "undecided" for x in c),
                clearance_fail=sum(x["clearance"] == "fail" for x in c), clearance_undecided=sum(x["clearance"] == "undecided" for x in c),
                not_converged=len(g) - len(c),
                ms=round(1e3 * float(np.median([x["seconds_limits"] + x["seconds_clearance"] for x in c])), 1) if c else None))
        b = [r["bend"] for r in s if r.get("bend")]
        row["bend"] = dict(angle=round(float(np.median([x["angle"] for x in b])), 2), field=round(float(np.median([x["field"] for x in b])), 3),
                           relative=round(float(np.median([x["relative"] for x in b])), 2),
                           over_tenth=sum(x["relative"] > 0.1 for x in b), over_one=sum(x["relative"] > 1 for x in b), n=len(b),
                           relatives=[round(x["relative"], 3) for x in b])
        out["methods"].append(row)
    return out


def clutter_results():
    """Q5: reach with forbidden balls."""
    d = load("q5_clutter.json")
    if not d:
        return None
    names = {"chained": "Chained planner with steering, balls avoided in the tree", "chained-check": "Chained planner with steering, final check only",
             "gradient": "Gradient spline optimisation, penetration penalty", "gradient-check": "Gradient spline optimisation, final check only"}
    q2 = {r["idx"]: r for r in (load("q2_steer.json") or {}).get("steer+shoot", [])}
    g3 = {r["idx"]: r for r in (load("p3_gradient.json") or {}).get("records", [])}
    ids = sorted({r["idx"] for r in d["chained"]})
    levels = sorted({r["level"] for r in d["chained"]})
    balls = {lv: len(next(r for r in d["chained"] if r["level"] == lv)["balls"]) for lv in levels}
    rows = []
    for key, name in names.items():
        if key not in d:
            continue
        free = (q2 if key.startswith("chained") else g3)
        row = dict(key=key, name=name, total=len(ids), free=sum(bool(free.get(i, {}).get("solved")) for i in ids), levels=[])
        for lv in levels:
            g = [r for r in d[key] if r["level"] == lv]
            s = [r for r in g if r["solved"]]
            row["levels"].append(dict(level=lv, balls=balls[lv], solved=len(s),
                                      seconds=round(float(np.median([r["seconds"] for r in s])), 2) if s else None,
                                      length=round(float(np.median([r["length"] for r in s])), 2) if s else None))
        rows.append(row)
    ex = []
    for lv in levels[-2:]:
        for key in ("chained", "gradient"):
            s = [r for r in d[key] if r["level"] == lv and r["solved"]]
            both = {r["idx"] for r in d["chained"] if r["level"] == lv and r["solved"]} & {r["idx"] for r in d["gradient"] if r["level"] == lv and r["solved"]}
            for r in [r for r in s if r["idx"] in both][:3]:
                ex.append(dict(key=key, level=lv, idx=r["idx"], length=round(r["length"], 2), points=r["points"], balls=r["balls"]))
    return dict(rows=rows, levels=levels, balls=balls, examples=ex)


def hybrid_results():
    """Q6: gradient search, conversion to tau-gauge pieces, restore, shorten."""
    d = load("q6_hybrid.json")
    if not d or "free" not in d:
        return None
    F = d["free"]
    H = {r["idx"]: r for r in F if r.get("length") is not None}
    q3d = load("q3_length.json") or {}
    G = {r["idx"]: r for r in q3d.get("gradient", []) if r.get("shortened")}
    C = {r["idx"]: r for r in q3d.get("chained", []) if r.get("shortened")}
    q2 = {r["idx"]: r for r in (load("q2_steer.json") or {}).get("steer+shoot", [])}
    k3 = sorted(set(H) & set(G) & set(C))
    out = dict(total=len(F), stages=[dict(name=n, count=sum(bool(r.get(key)) for r in F)) for n, key in
                                    (("Gradient method finds a wire", "gradient_solved"), ("Refitted as a smooth spline", "refit"),
                                     ("Cut into tau-gauge pieces", "converted"), ("Field and junctions restored", "restored"),
                                     ("Passes the common requirements", "valid"))],
               final=len(H), beyond_chained=sum(1 for i in H if not q2.get(i, {}).get("solved")),
               chained_unsolved=sum(1 for r in q2.values() if not r["solved"]),
               common=len(k3), hybrid=round(float(np.median([H[i]["length"] for i in k3])), 2),
               spline=round(float(np.median([G[i]["after"]["length"] for i in k3])), 2),
               chained=round(float(np.median([C[i]["after"]["length"] for i in k3])), 2),
               points=[dict(idx=i, h=round(H[i]["length"], 3), g=round(G[i]["after"]["length"], 3) if i in G else None,
                            c=round(C[i]["after"]["length"], 3) if i in C else None) for i in sorted(H)], clutter=[])
    q5d = load("q5_clutter.json") or {}
    for lv in sorted({r["level"] for r in d.get("clutter", [])}):
        R = [r for r in d["clutter"] if r["level"] == lv]
        Hc = {r["idx"] for r in R if r.get("length") is not None}
        ch = {r["idx"] for r in q5d.get("chained", []) if r["level"] == lv and r["solved"]}
        out["clutter"].append(dict(level=lv, balls=len(R[0]["balls"]), total=len(R), gradient=sum(r["gradient_solved"] for r in R),
                                   hybrid=len(Hc), chained=len(ch), beyond_chained=len(Hc - ch)))
    return out


def fair_rows():
    """P3: each method without and with the common requirements."""
    rows = []
    for name, before, after in (("Chained planner", "p2_chain.json", "p3_chain.json"),
                                ("Chained planner, clearance in the tree", "p2_chain.json", "p4_clearance.json"),
                                ("Straight-segment tree", "n3_A.json", "p3_segments.json"),
                                ("Gradient spline optimisation", "n3_B.json", "p3_gradient.json")):
        b, a = load(before), load(after)
        if not (a and b):
            continue
        sa = [r for r in a["records"] if r["solved"]]
        why = {}
        for r in a["records"]:
            for k, v in r["reasons"].items():
                if k != "ok":
                    why[k] = why.get(k, 0) + v
        rows.append(dict(method=name, total=len(a["records"]), before=sum(r["solved"] for r in b["records"]), after=len(sa),
                         seconds=round(float(np.median([r["seconds"] for r in sa])), 1) if sa else None,
                         length=round(float(np.median([r["length"] for r in sa])), 2) if sa else None,
                         rejected=why))
    p5, base = load("p5_lead.json"), load("p2_chain.json")
    if p5 and base:
        for key, label in (("precheck", "Chained planner, lead checked before finishing"),
                           ("outward", "Chained planner, lead checked and wire ending outward")):
            recs = p5[key]
            sa = [r for r in recs if r["solved"]]
            why = {}
            for r in recs:
                for k, v in r["reasons"].items():
                    if k != "ok":
                        why[k] = why.get(k, 0) + v
            rows.insert(2 + (key == "outward"), dict(
                method=label, total=len(recs), before=sum(r["solved"] for r in base["records"]), after=len(sa),
                seconds=round(float(np.median([r["seconds"] for r in sa])), 1) if sa else None,
                length=round(float(np.median([r["length"] for r in sa])), 2) if sa else None, rejected=why))
    q2 = load("q2_steer.json")
    if q2:
        for key, label in (("steer+shoot", "Chained planner, with linear steering"),
                           ("steer", "Chained planner, steering only, no shooting")):
            recs = q2.get(key)
            if not recs:
                continue
            sa = [r for r in recs if r["solved"]]
            why = {}
            for r in recs:
                for k, v in r["reasons"].items():
                    if k != "ok":
                        why[k] = why.get(k, 0) + v
            at = next(i for i, r in enumerate(rows) if r["method"].startswith("Straight"))
            rows.insert(at, dict(method=label, total=len(recs), before=None, after=len(sa),
                                seconds=round(float(np.median([r["seconds"] for r in sa])), 2) if sa else None,
                                length=round(float(np.median([r["length"] for r in sa])), 2) if sa else None, rejected=why))
    return rows


def milestones():
    out = []
    for line in open(os.path.join(ROOT, "PROGRESS.md")):
        m = re.match(r"\|\s*([MNPQR]\d)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*$", line)
        if m:
            out.append(dict(id=m.group(1), topic=m.group(2), status=m.group(3)))
    return out


def gather():
    import m6_gluing as m6
    data = {k: load(f) for k, _, f in METHODS}
    n2 = data["tau"]["records"]
    by = {k: ({r["idx"]: r for r in d["records"]} if d else {}) for k, d in data.items()}
    solved_tau = [r["idx"] for r in n2 if r["solved"]]
    unsolved = [r["idx"] for r in n2 if not r["solved"]]
    idxs_B = set(solved_tau[:24] + unsolved[:16])
    geo = baseline_geometry(idxs_B)
    targets = []
    for r in n2:
        i = r["idx"]
        res, g = {}, {}
        for k, _, _ in METHODS:
            q = by[k].get(i)
            if q is None:
                continue
            e = dict(solved=bool(q["solved"]), seconds=round(q.get("seconds", float("nan")), 3))
            if q["solved"]:
                err = q.get("error_extrap", q.get("error"))
                e.update(length=round(q["length"], 3), kmax=round(q["max_curvature"], 2),
                         rmin=round(q["R_min"], 3), err=float("%.1e" % err))
            res[k] = e
        if r["solved"]:
            g["tau"] = rnd(tau_points(r))
        for k in ("seg", "grad"):
            q = geo[k].get(str(i))
            if q and q["solved"]:
                g[k] = q["points"]
        for k in ("multi", "clear"):
            q = by[k].get(i)
            if q and q.get("points"):
                g[k] = rnd(resample(q["points"]))
        for k in ("noswitch", "chain"):
            q = by[k].get(i)
            if q and q.get("geometry"):
                pts = [np.array(pc["points"]) for pc in q["geometry"]]
                g[k] = rnd(resample(np.vstack([x[:-1] for x in pts[:-1]] + [pts[-1]])))
        targets.append(dict(idx=i, t=rnd(r["target"]), mag=round(r["magnitude"], 4), res=res, geo=g))
    methods = []
    for k, name, _ in METHODS:
        recs = list(by[k].values())
        if not recs:
            continue
        s = [q for q in recs if q["solved"]]
        methods.append(dict(key=k, name=name, solved=len(s), total=len(recs),
                            median_seconds=round(float(np.median([q["seconds"] for q in s])), 2) if s else None,
                            median_length=round(float(np.median([q["length"] for q in s])), 2) if s else None,
                            median_kmax=round(float(np.median([q["max_curvature"] for q in s])), 1) if s else None))
    common = [i for i in by["tau"] if all(by[k].get(i, {}).get("solved") for k in ("tau", "seg", "grad"))]
    return dict(
        asof=time.strftime("%Y-%m-%d %H:%M"),
        loop=rnd(m6.loop_points(160)), loop_field=rnd(m6.LOOP_FIELD), junction=rnd(m6.loop_points(1)[0]),
        loop_tangent=rnd(m6.LOOP_TANGENT),
        limits=dict(R_min=0.5, R_max=8.0, kappa_max=10.0, budget=data["tau"]["budget"]),
        bands=BANDS, methods=methods, targets=targets, milestones=milestones(),
        closed=load("n4_closed_coil.json"),
        copper=copper_rows(),
        flat_search=load("n8_flat_search.json"),
        junctions=junction_summary(),
        chain=chain_designs(),
        closed_search=closed_search(),
        length=length_results(),
        steer=steer_results(),
        joint=joint_results(),
        planner_steering=planner_steering(),
        lead=lead_results(),
        routing=routing_results(),
        init=init_results(),
        length_fair=length_fair(),
        certify=certify_results(),
        clutter=clutter_results(),
        hybrid=hybrid_results(),
        fair=fair_rows(),
        robustness=dict(validity=(load("n7_robustness_1.json") or {}).get("validity"),
                        sampling=(load("n7_robustness_2.json") or {}).get("sampling_gap")),
        common=dict(n=len(common), median_length={
            k: round(float(np.median([by[k][i]["length"] for i in common])), 2) for k in ("tau", "seg", "grad")}),
    )


def export():
    os.makedirs(VIZ, exist_ok=True)
    d = gather()
    path = os.path.join(VIZ, "data.json")
    json.dump(d, open(path, "w"), separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path) / 1024:.0f} KB): "
          f"{len(d['targets'])} targets, methods {[m['key'] for m in d['methods']]}, "
          f"geometry: " + ", ".join(f"{k} {sum(k in t['geo'] for t in d['targets'])}" for k, _, _ in METHODS))
    return d


# ------------------------------------------------------------------ figures

SERIES = {"tau": "#257de0", "seg": "#f47230", "grad": "#00b894", "multi": "#f2a600", "clear": "#ee7fac",
          "noswitch": "#008a17", "chain": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def figures(d=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = d or json.load(open(os.path.join(VIZ, "data.json")))
    os.makedirs(FIG, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 140})
    names = {m["key"]: m["name"] for m in d["methods"]}
    T = d["targets"]

    # 1. reach: one panel per method, solved = filled, not solved = hollow
    keys = [m["key"] for m in d["methods"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.3), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        x = np.array([-t["t"][1] for t in T])
        y = np.array([t["mag"] for t in T])
        s = np.array([t["res"].get(k, {}).get("solved", False) for t in T])
        ax.scatter(x[~s], y[~s], s=26, facecolors="none", edgecolors=SERIES[k], linewidths=1.1, label="not solved")
        ax.scatter(x[s], y[s], s=26, color=SERIES[k], edgecolors="white", linewidths=0.6, label="solved")
        ax.set_title(f"{names[k]}\n{s.sum()} of {len(s)} solved", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("target component in the loop's own sense")
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].set_ylabel("target field magnitude")
    np.atleast_1d(axes)[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "reach.png"))
    plt.close(fig)

    # 2. solved fraction by magnitude band
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        for b, (lo, hi) in enumerate(d["bands"]):
            g = [t for t in T if lo <= t["mag"] < hi]
            n = sum(t["res"].get(k, {}).get("solved", False) for t in g)
            xb = b + (j - (len(keys) - 1) / 2) * w
            ax.bar(xb, n / len(g), width=w * 0.86, color=SERIES[k], label=names[k] if b == 0 else None)
            ax.text(xb, n / len(g) + 0.02, f"{n}/{len(g)}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(range(len(d["bands"])))
    ax.set_xticklabels([f"{lo:.2f}–{hi:.2f}" for lo, hi in d["bands"]])
    ax.set_xlabel("target field magnitude")
    ax.set_ylabel("fraction solved")
    ax.set_ylim(0, 1.18)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "solved_by_magnitude.png"))
    plt.close(fig)

    # 3. gallery: wires of a few targets, all methods that have geometry
    pick = [t for t in T if len(t["geo"]) >= 3][:6] or [t for t in T if t["geo"]][:6]
    if pick:
        fig = plt.figure(figsize=(3.3 * 3, 3.2 * ((len(pick) + 2) // 3)))
        loop = np.array(d["loop"])
        for n, t in enumerate(pick):
            ax = fig.add_subplot((len(pick) + 2) // 3, 3, n + 1, projection="3d")
            ax.plot(*loop.T, color="#9c9c9c", linewidth=1.2)
            for k, pts in t["geo"].items():
                p = np.array(pts)
                ax.plot(*p.T, color=SERIES[k], linewidth=1.6, label=names.get(k, k))
            ax.scatter([0], [0], [0], color=INK, s=14)
            ax.set_title(f"target {t['idx']}: ({t['t'][0]:.2f}, {t['t'][1]:.2f}, {t['t'][2]:.2f})", fontsize=8, color=INK)
            ax.set_box_aspect((1, 1, 1))
            lim = 2.2
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            ax.tick_params(labelsize=6)
            if n == 0:
                ax.legend(frameon=False, fontsize=6, loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "design_gallery.png"))
        plt.close(fig)
    # 5. copper: final lengths on the arc problems
    rows = d.get("copper")
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
        for ax, ang in zip(axes, (0.2, 0.4)):
            g = [r for r in rows if abs(r["angle"] - ang) < 1e-9]
            for j, r in enumerate(g):
                col = SERIES["seg"] if r["method"].startswith("Straight") else SERIES["grad"] if r["method"].startswith("Gradient") else SERIES["tau"]
                vals = [v for v in r["lengths"] if v is not None]
                ax.scatter(vals, [j] * len(vals), color=col, s=30, edgecolors="white", linewidths=0.6, zorder=3)
                miss = sum(v is None for v in r["lengths"])
                if miss:
                    ax.text(ax.get_xlim()[1], j, f"  {miss} not solved", va="center", fontsize=7, color=INK2)
            ax.axvline(2 * ang, color=INK, linewidth=1.0)
            ax.text(2 * ang, len(g) - 0.4, " circular arc", fontsize=7.5, color=INK, va="bottom")
            ax.set_yticks(range(len(g)))
            ax.set_yticklabels([r["method"] for r in g] if ang == 0.2 else [""] * len(g), fontsize=7.5)
            ax.set_ylim(-0.6, len(g) + 0.2)
            ax.invert_yaxis()
            ax.set_xlabel("wire length (one dot per run)")
            ax.set_title(f"field of a {ang} rad arc", fontsize=9, color=INK, loc="left")
            ax.grid(axis="x", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "copper_lengths.png"))
        plt.close(fig)

    # 6. robustness: validity by wire family and thresholds
    rob = (d.get("robustness") or {}).get("validity")
    if rob:
        settings = [(0.5, 10.0), (0.25, 10.0), (1.0, 10.0), (0.5, 5.0), (0.5, 20.0)]
        labels = ["baseline\nfloor 0.5, bend 10", "floor 0.25", "floor 1.0", "bend 5", "bend 20"]
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.2), sharey=True)
        for a_row, fam in zip(axes, ("trigonometric", "helix")):
            for ax, order in zip(a_row, ("order2", "order3")):
                for j, delta in enumerate((0.01, 0.03, 0.3)):
                    vals = [next(r[order] for r in rob if r["family"] == fam and r["R_min"] == s[0]
                                 and r["kappa_max"] == s[1] and abs(r["delta"] - delta) < 1e-9) for s in settings]
                    x = np.arange(len(settings)) + (j - 1) * 0.26
                    ax.bar(x, vals, width=0.23, color=[SERIES["tau"], SERIES["seg"], SERIES["grad"]][j],
                           label=f"target moved by {delta} of the wire scale" if (fam == "trigonometric" and order == "order2") else None)
                ax.set_xticks(range(len(settings)))
                ax.set_xticklabels(labels, fontsize=7)
                ax.set_ylim(0, 1.05)
                ax.grid(axis="y", color=GRID, linewidth=0.6)
                ax.set_axisbelow(True)
                ax.set_title(f"{fam} wires, {'linear' if order == 'order2' else 'tangent-continuous'} connection", fontsize=8.5, color=INK, loc="left")
            a_row[0].set_ylabel("fraction within limits")
        axes[0][0].legend(frameon=False, fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "robustness_validity.png"))
        plt.close(fig)

    # 7. flat-output search: residual against polynomial degree
    fs = d.get("flat_search")
    if fs:
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        names = {"planted": "control: planted solution", "leaf": "control: two rows (leaf output)", "full": "the open problem: all three rows"}
        cols = {"planted": SERIES["grad"], "leaf": SERIES["seg"], "full": SERIES["tau"]}
        for k in ("planted", "leaf", "full"):
            g = sorted([r for r in fs if r["problem"] == k], key=lambda r: r["degree"])
            ax.semilogy([r["degree"] for r in g], [r["rms_minor"] for r in g], marker="o", markersize=5,
                        linewidth=2, color=cols[k])
            ax.text(g[-1]["degree"] + 0.1, g[-1]["rms_minor"], names[k], fontsize=7.5, color=INK, va="center")
        ax.set_xlim(1.8, 10.6)
        ax.set_xticks(range(2, 8))
        ax.set_xlabel("polynomial degree of the trial map")
        ax.set_ylabel("distance from rank 1 (residual)")
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title("Search for a fully flat output: the residual stalls", fontsize=9, color=INK, loc="left")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "flat_search.png"))
        plt.close(fig)

    # 8. junction primitive
    J = d.get("junctions")
    if J:
        fig = plt.figure(figsize=(10.2, 3.6))
        ax = fig.add_subplot(1, 2, 1)
        labels = {"scored": "chart chosen by score", "random": "any valid chart", "same": "no junction (same chart)"}
        cols = {"scored": SERIES["tau"], "random": SERIES["seg"], "same": "#9c9c9c"}
        for j, k in enumerate(("scored", "random", "same")):
            m = J["methods"][k]
            vals = [m["first"] / J["n"], m["walk"] / J["n"], m["turn"] / J["n"]]
            x = np.arange(3) + (j - 1) * 0.27
            ax.bar(x, vals, width=0.24, color=cols[k], label=labels[k])
            for xi, v in zip(x, vals):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7, color=INK2)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["a first step\nwithin limits", "a 4-step\ncontinuation", "turned back across\nthe old chart's tau"], fontsize=8)
        ax.set_ylabel(f"fraction of {J['n']} branch ends")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        ax.set_title("What a junction buys at a branch end", fontsize=9, color=INK, loc="left")
        if J["examples"]:
            ax3 = fig.add_subplot(1, 2, 2, projection="3d")
            ex = J["examples"][0]
            o, nw = np.array(ex["old"]), np.array(ex["new"])
            ax3.plot(*o.T, color=SERIES["tau"], linewidth=2, label="branch in the z chart")
            ax3.plot(*nw.T, color=SERIES["seg"], linewidth=2, label="continuation in the chosen chart")
            ax3.scatter(*o[-1], color=INK, s=16)
            ax3.scatter([0], [0], [0], color=INK, s=14)
            ax3.text(0, 0, 0, " A", fontsize=8, color=INK2)
            ax3.set_box_aspect((1, 1, 1))
            lim = 2.1
            ax3.set_xlim(-lim, lim); ax3.set_ylim(-lim, lim); ax3.set_zlim(-0.2, 2 * lim - 0.2)
            ax3.tick_params(labelsize=6)
            ax3.legend(frameon=False, fontsize=7, loc="upper left")
            ax3.set_title("One continuation that turns back (black dot: junction)", fontsize=8.5, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "junction_primitive.png"))
        plt.close(fig)

    # 9. chained designs: pieces coloured by chart, junctions marked
    CH = d.get("chain")
    if CH and CH["designs"]:
        pick = [x for x in CH["designs"] if x["variant"] == "reach"][:6] or [x for x in CH["designs"] if x["variant"] == "chained"][:6]
        cols = [SERIES["tau"], SERIES["seg"], SERIES["grad"], SERIES["multi"]]
        fig = plt.figure(figsize=(3.4 * 3, 3.3 * ((len(pick) + 2) // 3)))
        loop = np.array(d["loop"])
        for n, x in enumerate(pick):
            ax = fig.add_subplot((len(pick) + 2) // 3, 3, n + 1, projection="3d")
            ax.plot(*loop.T, color="#9c9c9c", linewidth=1.0)
            for k, pc in enumerate(x["pieces"]):
                p = np.array(pc["points"])
                ax.plot(*p.T, color=cols[k % 4], linewidth=2.0)
                if k > 0:
                    ax.scatter(*p[0], color=INK, s=14, zorder=5)
            ax.scatter([0], [0], [0], color=INK, s=12)
            ax.set_box_aspect((1, 1, 1))
            lim = 2.2
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            ax.tick_params(labelsize=6)
            ax.set_title(f"{x['label']}: {x['n_pieces']} pieces, length {x['length']:.2f}", fontsize=8, color=INK)
        fig.suptitle("Chained designs for targets opposing the loop (colour = chart, black dots = junctions)", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "chained_designs.png"))
        plt.close(fig)

    # 11. closed coils found by search
    CS = d.get("closed_search")
    if CS and CS["designs"]:
        pick = CS["designs"][:6]
        cols = [SERIES["tau"], SERIES["seg"], SERIES["grad"], SERIES["multi"]]
        fig = plt.figure(figsize=(3.4 * 3, 3.4 * ((len(pick) + 2) // 3)))
        for n, x in enumerate(pick):
            ax = fig.add_subplot((len(pick) + 2) // 3, 3, n + 1, projection="3d")
            for q in x["before"]:
                ax.plot(*np.array(q).T, color="#9c9c9c", linewidth=0.9, linestyle="--")
            for k, pc in enumerate(x["pieces"]):
                q = np.array(pc["points"])
                ax.plot(*q.T, color=cols[k % 4], linewidth=2.0)
                ax.scatter(*q[0], color=INK, s=10, zorder=5)
            ax.scatter([0], [0], [0], color=INK, s=12)
            tg = np.array(x["target"])
            ax.plot(*np.stack([np.zeros(3), tg / np.linalg.norm(tg) * x["radius"] * 0.8]).T, color=INK, linewidth=1.2)
            lim = max(x["rmax"], 1.5)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            ax.set_box_aspect((1, 1, 1))
            ax.tick_params(labelsize=6)
            ax.set_title(f"{x['label']}: {x['n_pieces']} pieces, length {x['length']:.1f} (circle {x['circle']:.1f})", fontsize=8, color=INK)
        fig.suptitle(f"Closed coils found by search: {CS['solved']} of {CS['total']} tasks "
                     "(colour = chart, dots = junctions, dashed = chain before closing, line = target field)", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "closed_search.png"))
        plt.close(fig)

    # 12. length before and after shortening
    LR = d.get("length")
    if LR and (LR.get("closed") or LR.get("open")):
        fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.9), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
        ax = axs[0]
        if LR.get("closed"):
            rows = sorted(LR["closed"]["rows"], key=lambda r: r["after"] / r["circle"])
            for j, r in enumerate(rows):
                ax.plot([r["before"] / r["circle"], r["after"] / r["circle"]], [j, j], color=GRID, linewidth=2, zorder=1)
            ax.scatter([r["before"] / r["circle"] for r in rows], range(len(rows)), s=22, color="#9c9c9c", label="as closed", zorder=2)
            ax.scatter([r["after"] / r["circle"] for r in rows], range(len(rows)), s=22, color=SERIES["chain"], label="shortened", zorder=3)
            ax.axvline(1.0, color=INK2, linewidth=0.8, linestyle="--")
            ax.set_xlabel("length / circle with the same field strength")
            ax.set_ylabel("closed coil (sorted)")
            ax.set_yticks([])
            ax.legend(frameon=False, fontsize=7)
            ax.set_title("Closed coils", fontsize=9, color=INK)
        ax = axs[1]
        if LR.get("open"):
            rows = [r for r in LR["open"]["rows"] if r["gradient"]]
            hi = max(max(r["before"] for r in rows), max(r["gradient"] for r in rows)) * 1.05
            ax.plot([0, hi], [0, hi], color=INK2, linewidth=0.8, linestyle="--")
            ax.scatter([r["gradient"] for r in rows], [r["before"] for r in rows], s=18, color="#9c9c9c", label="chained, as planned")
            ax.scatter([r["gradient"] for r in rows], [r["after"] for r in rows], s=18, color=SERIES["chain"], label="chained, shortened")
            ax.set_xlabel("length, gradient spline optimisation (same target)")
            ax.set_ylabel("length, chained planner")
            ax.set_xlim(0, hi); ax.set_ylim(0, hi)
            ax.legend(frameon=False, fontsize=7, loc="upper left")
            ax.set_title("Open designs under the common requirements", fontsize=9, color=INK)
        ax = axs[2]
        if LR.get("arcs"):
            rows = [r for r in LR["arcs"] if r["floor"] == 0.5]
            for j, r in enumerate(rows):
                for k, (key, col, name) in enumerate((("phase2", SERIES["tau"], "single branch, shrinking bound (Phase 2)"),
                                                     ("gradient", SERIES["grad"], "gradient spline"),
                                                     ("segments", SERIES["seg"], "straight segments"),
                                                     ("before", "#9c9c9c", "chained, as planned"),
                                                     ("after", SERIES["chain"], "chained, shortened"))):
                    v = [x / r["arc"] for x in r[key]]
                    ax.scatter(v, [j + 0.14 * (k - 2)] * len(v), s=18, color=col, label=name if j == 0 else None)
            ax.axvline(1.0, color=INK2, linewidth=0.8, linestyle="--")
            ax.set_xscale("log")
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([f"arc {r['angle']} rad" for r in rows], fontsize=8)
            ax.set_xlabel("length / arc length (known good design)")
            ax.legend(frameon=False, fontsize=6, loc="upper right")
            ax.set_title("Circular-arc problems, floor 0.5", fontsize=9, color=INK)
        for ax in axs:
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "length.png"))
        plt.close(fig)

    # 13. linear steering
    ST = d.get("steer")
    if ST:
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
        show = [("two-stage, 8 knots", SERIES["chain"], "linear steering (two solves)"),
                ("two-stage, 8 knots, tau^4 weight, best of 7 spans", SERIES["grad"], "linear steering, best of 7 extents"),
                ("shooting on the truth piece's controls", SERIES["seg"], "shooting (iterative)")]
        for ax, fixed, title in ((axs[0], False, "End of the wire free"), (axs[1], True, "End state fixed as well")):
            for name, col, lab in show:
                s = next((x for x in ST["summary"] if x["method"] == name and x["fixed_end"] == fixed), None)
                if s is None:
                    continue
                y = [100 * s["ok"][str(o)] for o in ST["offsets"]]
                ax.plot(range(len(y)), y, color=col, linewidth=2, marker="o", markersize=6, label=f"{lab}, {s['ms']:.1f} ms")
            ax.set_xticks(range(len(ST["offsets"])))
            ax.set_xticklabels([str(o) for o in ST["offsets"]])
            ax.set_xlabel("size of the change asked of the field (typical field of a piece: 0.5)")
            ax.set_title(title, fontsize=9, color=INK)
            ax.set_ylim(0, 105)
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            ax.legend(frameon=False, fontsize=7, loc="lower left" if not fixed else "upper right")
        axs[0].set_ylabel("connections within the limits (%)")
        fig.suptitle(f"Linear steering on {ST['n']} random pieces: exact field every time; the limits decide", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "steering.png"))
        plt.close(fig)

    # 14. length under equal shortening
    LF = d.get("length_fair")
    if LF and LF["rows"]:
        fig, axs = plt.subplots(1, len(LF["rows"]), figsize=(5.0 * len(LF["rows"]), 4.2), squeeze=False)
        for ax, row in zip(axs[0], LF["rows"]):
            g = [q["g"] for q in row["points"]]; c = [q["c"] for q in row["points"]]
            hi = max(max(g), max(c)) * 1.05
            ax.plot([0, hi], [0, hi], color=INK2, linewidth=0.8, linestyle="--")
            ax.scatter(g, c, s=20, color=SERIES["chain"])
            ax.set_xlim(0, hi); ax.set_ylim(0, hi)
            ax.set_xlabel("gradient method, shortened" + (" (longer effort)" if row["key"] == "gradient_strong" else ""))
            ax.set_ylabel("chained planner with steering, shortened")
            ax.set_title(f"{row['common']} targets both solve: chained shorter on {row['chained_shorter']}\n"
                         f"medians {row['chained_after']} against {row['gradient_after']}", fontsize=9, color=INK)
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        fig.suptitle("Wire length when both methods are shortened the same way (below the line: chained is shorter)", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "length_fair.png"))
        plt.close(fig)

    # 15. certified checks and the lead's bend
    CR = d.get("certify")
    if CR and CR["methods"]:
        fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw=dict(width_ratios=[1.5, 1]))
        ax = axs[0]
        labels, xs = [], 0
        for m in CR["methods"]:
            for stg in m["stages"]:
                parts = [("certified", stg["certified"], SERIES["grad"]),
                         ("not decided", stg["limits_undecided"] + stg["clearance_undecided"], "#c9c9c9"),
                         ("definite violation", stg["checked"] - stg["certified"] - stg["limits_undecided"] - stg["clearance_undecided"], SERIES["seg"]),
                         ("could not be re-solved", stg["not_converged"], INK2)]
                bottom = 0
                for name, v, col in parts:
                    v = max(v, 0)
                    ax.bar(xs, v, bottom=bottom, color=col, width=0.7, label=name if xs == 0 else None, edgecolor="white", linewidth=1)
                    bottom += v
                ax.text(xs, bottom + 1.5, str(stg["certified"]), ha="center", fontsize=8, color=INK)
                labels.append(("chained" if m["key"] == "chained" else "gradient") + "\n" + stg["label"].replace(", ", ",\n").replace(" with ", "\nwith "))
                xs += 1
            xs += 0.5
        pos = [0, 1, 2, 3.5, 4.5, 5.5][: len(labels)]
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("designs")
        ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2)
        ax.set_ylim(0, 150)
        ax.set_title("Designs passing the certified checks (number above each bar)", fontsize=9, color=INK)
        ax = axs[1]
        bins = np.logspace(-3, 1, 25)
        for m, col in zip(CR["methods"], (SERIES["chain"], SERIES["grad"])):
            ax.hist(np.clip(m["bend"]["relatives"], 1e-3, 10), bins=bins, color=col, alpha=0.6, label=m["name"])
        ax.set_xscale("log")
        ax.axvline(1.0, color=INK2, linewidth=0.8, linestyle="--")
        ax.set_xlabel("field of the lead's bend / target field")
        ax.set_ylabel("designs")
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("What a bend in the lead adds, if ignored", fontsize=9, color=INK)
        for ax in axs:
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "certified.png"))
        plt.close(fig)

    # 16. clutter
    CL = d.get("clutter")
    if CL:
        fig = plt.figure(figsize=(12.0, 4.0))
        ax = fig.add_subplot(1, 3, 1)
        style = {"chained": (SERIES["chain"], "-"), "chained-check": (SERIES["chain"], "--"), "gradient": (SERIES["grad"], "-"), "gradient-check": (SERIES["grad"], "--")}
        for row in CL["rows"]:
            col, ls = style[row["key"]]
            y = [row["free"]] + [l["solved"] for l in row["levels"]]
            ax.plot(range(len(y)), y, color=col, linestyle=ls, marker="o", markersize=5, linewidth=2,
                    label=row["name"].replace("Chained planner with steering", "chained").replace("Gradient spline optimisation", "gradient"))
        ax.set_xticks(range(len(CL["levels"]) + 1))
        ax.set_xticklabels(["0"] + [str(CL["balls"][lv]) for lv in CL["levels"]])
        ax.set_xlabel("forbidden balls")
        ax.set_ylabel(f"targets solved, of {CL['rows'][0]['total']}")
        ax.set_ylim(0, CL["rows"][0]["total"] + 3)
        ax.legend(frameon=False, fontsize=6.5, loc="lower left")
        ax.grid(True, color=GRID, linewidth=0.6)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_title("Reach with obstacles", fontsize=9, color=INK)
        loop = np.array(d["loop"])
        uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 14), np.linspace(0, np.pi, 8))
        lv = CL["levels"][-1]
        for k, key in enumerate(("chained", "gradient")):
            e = next((x for x in CL["examples"] if x["key"] == key and x["level"] == lv), None)
            if e is None:
                continue
            ax = fig.add_subplot(1, 3, 2 + k, projection="3d")
            ax.plot(*loop.T, color="#9c9c9c", linewidth=1.0)
            for bx, by, bz, br in e["balls"]:
                ax.plot_wireframe(bx + br * np.cos(uu) * np.sin(vv), by + br * np.sin(uu) * np.sin(vv), bz + br * np.cos(vv),
                                  color="#c9c9c9", linewidth=0.3)
            pts = np.array(e["points"])
            ax.plot(*pts.T, color=SERIES["chain"] if key == "chained" else SERIES["grad"], linewidth=2.2)
            end = pts[-1]
            ax.plot(*np.stack([end, end * 3.0 / np.linalg.norm(end)]).T, color=INK2, linewidth=1.0, linestyle="--")
            ax.scatter([0], [0], [0], color=INK, s=12)
            ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4); ax.set_zlim(-2.4, 2.4)
            ax.set_box_aspect((1, 1, 1))
            ax.tick_params(labelsize=6)
            ax.set_title(f"{key}, target {e['idx']}, {CL['balls'][lv]} balls: length {e['length']}", fontsize=8, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "clutter.png"))
        plt.close(fig)

    # 17. hybrid
    HY = d.get("hybrid")
    if HY:
        fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
        ax = axs[0]
        names = [s["name"] for s in HY["stages"]]
        vals = [s["count"] for s in HY["stages"]]
        ax.barh(range(len(vals)), vals, color=SERIES["chain"], height=0.6)
        for j, v in enumerate(vals):
            ax.text(v + 1.5, j, str(v), va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, HY["total"] + 12)
        ax.set_xlabel(f"targets, of {HY['total']}")
        ax.set_title("Hybrid pipeline: how many designs survive each stage", fontsize=9, color=INK)
        ax = axs[1]
        pg = [(q["g"], q["h"]) for q in HY["points"] if q["g"]]
        pc = [(q["c"], q["h"]) for q in HY["points"] if q["c"]]
        hi = max(max(max(a) for a in pg), max(max(a) for a in pc)) * 1.05
        ax.plot([0, hi], [0, hi], color=INK2, linewidth=0.8, linestyle="--")
        ax.scatter(*zip(*pg), s=16, color=SERIES["grad"], label="against the gradient wire shortened as a spline")
        ax.scatter(*zip(*pc), s=16, color=SERIES["chain"], label="against the chained planner's wire, shortened")
        ax.set_xlim(0, hi); ax.set_ylim(0, hi)
        ax.set_xlabel("length, parent method")
        ax.set_ylabel("length, hybrid")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        ax.set_title("Above the line: the hybrid's wire is longer", fontsize=9, color=INK)
        for ax in axs:
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "hybrid.png"))
        plt.close(fig)

    # 10. fair comparison
    FR = d.get("fair")
    if FR:
        fig, ax = plt.subplots(figsize=(9.6, 3.6))
        colmap = {"Chained": SERIES["chain"], "Straight": SERIES["seg"], "Gradient": SERIES["grad"]}
        cols = [next(v for k, v in colmap.items() if r["method"].startswith(k)) for r in FR]
        for j, r in enumerate(FR):
            if r["before"] is not None:
                ax.bar(j - 0.2, r["before"], width=0.36, color=cols[j], alpha=0.35)
                ax.text(j - 0.2, r["before"] + 2, str(r["before"]), ha="center", fontsize=8, color=INK2)
            ax.bar(j + 0.2, r["after"], width=0.36, color=cols[j])
            ax.text(j + 0.2, r["after"] + 2, str(r["after"]), ha="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(FR)))
        ax.set_xticklabels([r["method"].replace(", ", ",\n").replace(" and ", "\nand ") for r in FR], fontsize=7)
        ax.set_ylabel("targets solved, of 120")
        ax.set_ylim(0, 135)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title("Each method's own requirements (pale) and the common requirements (solid)", fontsize=9, color=INK, loc="left")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fair_comparison.png"))
        plt.close(fig)

    # 4. closed coil
    C = d.get("closed")
    if C:
        fig = plt.figure(figsize=(5.2, 4.6))
        ax = fig.add_subplot(111, projection="3d")
        refp = np.array(C["reference_points"])
        ax.plot(*refp.T, color="#9c9c9c", linewidth=0.9, linestyle=":", label="reference curve")
        colors = {"B1": SERIES["tau"], "B2": SERIES["tau"], "C1": SERIES["seg"], "C2": SERIES["grad"]}
        for pc in C["geometry"]:
            p = np.array(pc["points"])
            ax.plot(*p.T, color=colors[pc["name"]], linewidth=2.0)
            ax.scatter(*p[0], color=INK, s=12)
            mid = p[len(p) // 2]
            ax.text(*mid, " " + pc["name"], fontsize=8, color=INK2)
        ax.scatter([0], [0], [0], color=INK, s=18)
        ax.text(0, 0, 0, " A", fontsize=8, color=INK2)
        ax.set_box_aspect((1, 1, 0.7))
        ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(-0.2, 1.8)
        ax.tick_params(labelsize=6)
        ax.set_title("Closed coil from four tau-gauge pieces in three charts\n(black dots are junctions)", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "closed_coil.png"))
        plt.close(fig)
    # 18. joint steering
    JT = d.get("joint")
    if JT:
        fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
        cols = {"Two-stage solve (Phase 4)": SERIES["seg"], "Joint solve (one quadratic equation)": SERIES["chain"],
                "Joint, curvature and peak weight, any of 6 rounds": SERIES["grad"],
                "Joint, curvature and peak weight, best of up to 13 charts": SERIES["tau"],
                "Reference: slow general optimiser, same chart (any certified curve found)": INK}
        JT = dict(JT, rows=[r for r in JT["rows"] if r["name"] in cols])
        xs = range(len(JT["offsets"]))
        for ax, fixed, title in ((axs[0], True, "End state fixed"), (axs[1], False, "End of the wire free")):
            for r in JT["rows"]:
                if r["fixed_end"] != fixed:
                    continue
                y = [100 * r["ok"][str(o)] for o in JT["offsets"]]
                ax.plot(xs, y, color=cols.get(r["name"], INK), linewidth=2, marker="o", markersize=6, linestyle="--" if r.get("reference") else "-",
                        label=f"{r['name'].split(' (any')[0]}, {r['ms']:.1f} ms")
            ax.set_xticks(list(xs))
            ax.set_xticklabels([str(o) for o in JT["offsets"]])
            ax.set_ylim(0, 105)
            ax.set_title(title, fontsize=9, color=INK)
            ax.set_xlabel("size of the change asked of the field")
            ax.legend(frameon=False, fontsize=6, loc="lower left")
        axs[0].set_ylabel("connections certified within the limits (%)")
        for r in JT["rows"]:
            if r["fixed_end"] and not r.get("reference"):
                axs[2].plot(xs, [r["kmax"][str(o)] for o in JT["offsets"]], color=cols.get(r["name"], INK), linewidth=2, marker="o", markersize=6, label=r["name"])
        axs[2].axhline(10, color=INK, linewidth=0.8, linestyle="--")
        axs[2].text(0.05, 10.8, "bend limit", fontsize=7, color=INK)
        axs[2].set_yscale("log")
        axs[2].set_xticks(list(xs))
        axs[2].set_xticklabels([str(o) for o in JT["offsets"]])
        axs[2].set_title("End state fixed: median peak curvature", fontsize=9, color=INK)
        axs[2].set_xlabel("size of the change asked of the field")
        axs[2].legend(frameon=False, fontsize=6, loc="upper left")
        for ax in axs:
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        fig.suptitle(f"Joint steering on {JT['n']} reference pieces, certified checks", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "joint_steering.png"))
        plt.close(fig)

    # 19. steering in the planner, and a coil closed by steering
    PS = d.get("planner_steering")
    if PS:
        fig = plt.figure(figsize=(12.5, 4.0))
        ax = fig.add_subplot(1, 2, 1)
        y = np.arange(len(PS["rows"]))[::-1]
        ax.barh(y + 0.19, [r["solved"] for r in PS["rows"]], height=0.36, color=SERIES["chain"], label="meets the common requirements (sampled)")
        ax.barh(y - 0.19, [r["certified"] for r in PS["rows"]], height=0.36, color=SERIES["grad"], label="certified")
        for yy, r in zip(y, PS["rows"]):
            ax.text(r["solved"] + 1, yy + 0.19, str(r["solved"]), va="center", fontsize=7, color=INK)
            ax.text(r["certified"] + 1, yy - 0.19, str(r["certified"]), va="center", fontsize=7, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([r["name"] for r in PS["rows"]], fontsize=7)
        ax.set_xlim(0, 135)
        ax.axvline(120, color=INK, linewidth=0.8, linestyle="--")
        ax.set_xlabel("targets solved of 120")
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=2)
        ax.set_title("Chained planner by kind of steering edge", fontsize=9, color=INK)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        if PS.get("ring_designs"):
            ax3 = fig.add_subplot(1, 2, 2, projection="3d")
            dsg = PS["ring_designs"][0]
            cols = [SERIES["chain"], SERIES["grad"], SERIES["seg"], SERIES["tau"]]
            for i, pts in enumerate(dsg["pieces"]):
                P_ = np.array(pts)
                ax3.plot(P_[:, 0], P_[:, 1], P_[:, 2], color=cols[i % 4], linewidth=2)
            ax3.scatter([0], [0], [0], color=INK, s=20)
            ax3.set_title(f"Coil closed by {len(dsg['pieces'])} steering solves ({dsg['label']}): length {dsg['length']} against circle {dsg['circle']}",
                          fontsize=8, color=INK)
            ax3.set_box_aspect((1, 1, 1))
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "planner_steering.png"))
        plt.close(fig)

    # 20. the lead inside the plan
    LD = d.get("lead")
    if LD:
        fig = plt.figure(figsize=(12.5, 4.0))
        ax = fig.add_subplot(1, 2, 1)
        labels = [f"{r['kind']}\n{r['method'].split(' (')[0]}" for r in LD["rows"]]
        y = np.arange(len(LD["rows"]))[::-1]
        ax.barh(y, [r["certified"] for r in LD["rows"]], height=0.55,
                color=[SERIES["chain"] if "Chained" in r["method"] else SERIES["grad"] for r in LD["rows"]])
        for yy, r in zip(y, LD["rows"]):
            ax.text(r["certified"] + 1, yy, f"{r['certified']} certified ({r['solved']} found)", va="center", fontsize=7, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlim(0, 160)
        ax.axvline(120, color=INK, linewidth=0.8, linestyle="--")
        ax.set_xlabel("targets of 120, wire and lead certified together")
        ax.set_title("Planned with the lead: the wire ends radially, so the lead needs no bend", fontsize=9, color=INK)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax3 = fig.add_subplot(1, 2, 2, projection="3d")
        th = np.linspace(0, 2 * np.pi, 200)
        ax3.plot(2 * np.sin(th), 0 * th, 2 * np.cos(th), color=INK2, linewidth=1)
        shown = set()
        for dsg in LD["designs"]:
            key = (dsg["kind"], dsg["method"])
            if key in shown or dsg["kind"] != "Radial end, anywhere":
                continue
            shown.add(key)
            P_ = np.array(dsg["points"])
            col = SERIES["chain"] if "Chained" in dsg["method"] else SERIES["grad"]
            ax3.plot(P_[:, 0], P_[:, 1], P_[:, 2], color=col, linewidth=2, label=f"{dsg['method'].split(' (')[0]}, target {dsg['idx']}")
            e = np.array(dsg["end"])
            lead = np.outer(np.linspace(1, 1.5, 2), e)
            ax3.plot(lead[:, 0], lead[:, 1], lead[:, 2], color=col, linewidth=1.2, linestyle="--")
        ax3.scatter([0], [0], [0], color=INK, s=20)
        ax3.legend(frameon=False, fontsize=7, loc="upper left")
        ax3.set_title("Wires ending radially (dashed: start of the lead); grey: supply loop", fontsize=8, color=INK)
        ax3.set_box_aspect((1, 1, 1))
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "lead_planned.png"))
        plt.close(fig)

    # 21. routing benchmark
    RT = d.get("routing")
    if RT:
        fig = plt.figure(figsize=(12.5, 4.2))
        ax = fig.add_subplot(1, 2, 1)
        y = np.arange(len(RT["rows"]))[::-1]
        ax.barh(y + 0.2, [r["chained"]["certified"] for r in RT["rows"]], height=0.38, color=SERIES["chain"], label="chained planner")
        ax.barh(y - 0.2, [r["gradient"]["certified"] for r in RT["rows"]], height=0.38, color=SERIES["grad"], label="gradient")
        for yy, r in zip(y, RT["rows"]):
            ax.text(r["chained"]["certified"] + 0.3, yy + 0.2, str(r["chained"]["certified"]), va="center", fontsize=7, color=INK)
            ax.text(r["gradient"]["certified"] + 0.3, yy - 0.2, str(r["gradient"]["certified"]), va="center", fontsize=7, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['kind']}: {r['env']}" for r in RT["rows"]], fontsize=7)
        ax.set_xlim(0, 22)
        ax.axvline(20, color=INK, linewidth=0.8, linestyle="--")
        ax.set_xlabel("tasks certified of 20")
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=2)
        ax.set_title("Routing through a shell with holes, 30 s per task", fontsize=9, color=INK)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        pick = next((x for x in RT["designs"] if x["method"].startswith("Gradient") and x["level"] == 4), RT["designs"][0] if RT["designs"] else None)
        if pick:
            ax3 = fig.add_subplot(1, 2, 2, projection="3d")
            th = np.linspace(0, 2 * np.pi, 200)
            ax3.plot(2 * np.sin(th), 0 * th, 2 * np.cos(th), color=INK2, linewidth=1)
            rr = np.random.default_rng(0)
            u = rr.normal(size=(2500, 3))
            u /= np.linalg.norm(u, axis=1)[:, None]
            axes_ = np.array(pick["env"]["axes"])
            solid = np.all(np.arccos(np.clip(u @ axes_.T, -1, 1)) >= pick["env"]["alpha"], axis=1)
            sh = 2.35 * u[solid]
            ax3.scatter(sh[:, 0], sh[:, 1], sh[:, 2], s=1, color=GRID, alpha=0.6)
            if pick["env"]["balls"]:
                B_ = np.array(pick["env"]["balls"])
                ax3.scatter(B_[:, 0], B_[:, 1], B_[:, 2], s=120, color=SERIES["seg"], alpha=0.5)
            P_ = np.array(pick["points"])
            ax3.plot(P_[:, 0], P_[:, 1], P_[:, 2], color=SERIES["grad"] if pick["method"].startswith("Gradient") else SERIES["chain"], linewidth=2)
            e = np.array(pick["end"])
            ax3.plot(*np.outer(np.linspace(1, 1.3, 2), e).T, color=INK, linewidth=1.2, linestyle="--")
            ax3.scatter([0], [0], [0], color=INK, s=20)
            ax3.set_title(f"{pick['method']}, level {pick['level']}, {pick['kind'].lower()}: shell (dots), wall (orange), wire, lead (dashed)", fontsize=7, color=INK)
            ax3.set_box_aspect((1, 1, 1))
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "routing.png"))
        plt.close(fig)

    # 22. steering as the gradient method's start
    IN = d.get("init")
    if IN and IN.get("A"):
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
        cols = [GRID, SERIES["chain"], SERIES["tau"], SERIES["grad"]]
        for ax, key, title in ((axs[0], "A", "Free space, kinked lead"), (axs[1], "B", "Radial end (lead planned in)")):
            P_ = IN.get(key)
            if not P_:
                continue
            y = np.arange(len(P_["bars"]))[::-1]
            ax.barh(y, [b["length"] for b in P_["bars"]], height=0.6, color=cols)
            for yy, b in zip(y, P_["bars"]):
                ax.text(b["length"] + 0.03, yy, f"{b['length']:.2f}", va="center", fontsize=7, color=INK)
            ax.set_yticks(y)
            ax.set_yticklabels([b["name"] for b in P_["bars"]] if key == "A" else [""] * len(y), fontsize=7)
            ax.set_xlim(0, max(b["length"] for b in P_["bars"]) * 1.2)
            ax.set_xlabel(f"median wire length on {P_['n']} common targets")
            ax.set_title(title, fontsize=9, color=INK)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        pr = np.array(IN["A"]["pairs"])
        axs[2].scatter(pr[:, 2], pr[:, 1], s=14, color=SERIES["tau"], label="gradient from the planner's design")
        axs[2].scatter(pr[:, 2], pr[:, 0], s=14, color=SERIES["chain"], marker="x", label="planner, own shortener")
        lim_ = [pr.min() * 0.95, pr.max() * 1.05]
        axs[2].plot(lim_, lim_, color=INK, linewidth=0.8, linestyle="--")
        axs[2].set_xlabel("gradient shortener from its own start: length")
        axs[2].set_ylabel("length")
        axs[2].set_title("Free space, per target (below the line: shorter)", fontsize=9, color=INK)
        axs[2].legend(frameon=False, fontsize=7, loc="upper left")
        axs[2].grid(True, color=GRID, linewidth=0.6)
        for s_ in ("top", "right"):
            axs[2].spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "initialiser.png"))
        plt.close(fig)

    print("wrote figures to", FIG, ":", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    data = None
    if cmd in ("export", "all"):
        data = export()
    if cmd in ("figures", "all"):
        figures(data)
