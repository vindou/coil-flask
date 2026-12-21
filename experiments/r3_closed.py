"""R3: closing a coil by steering, with the R2 primitive.

As experiments/q2_closed.py (same tasks, seeds and chains): the tail of a
chain built by the P6 search is replaced, from one of the last piece's knots,
by a connection that ends at the start state and supplies the field still
missing.  Q2 used the two-stage solve in the last piece's chart (0 of 107
connections within the limits).  Here: steer.connect_world, i.e. joint solves
with curvature-weighted rounds, in the last chart and up to 12 others.
A closed coil is then checked as a whole: direct Biot-Savart at two
resolutions, certified limits on every piece.

A second test, "ring", closes a coil by steering alone (see ring_one).

Usage: python3 experiments/r3_closed.py [processes] [n_tasks]
       python3 experiments/r3_closed.py ring [processes] [n_tasks]
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coilflat import certify as ce  # noqa: E402
from coilflat import chain as cn  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat import steer  # noqa: E402
import p6_closed as p6  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")


def run_one(idx):
    rng = np.random.default_rng(9000 + idx)
    task = p6.make_task(rng)
    srng = np.random.default_rng(19000 + idx)
    rec = dict(idx=idx, chains=0, connections=0, connections_within=0, closed=False, seconds_steering=0.0,
               target=task["target"].tolist(), radius=task["radius"])
    for _ in range(6):
        out = p6.build_chain(task, rng, time_limit=5)
        if out is None:
            continue
        rec["chains"] += 1
        pieces = cn.rebuild(out[0], out[1])
        ch, br = pieces[-1]
        dirn = np.sign(br.taus[-1] - br.taus[0])
        before = cn.chain_field(pieces[:-1], p6.K) if len(pieces) > 1 else np.zeros(3)
        for k in range(len(br.taus) - 2, -1, -1):
            head = pl.TauBranch(br.taus[:k + 1], br.P[:k + 1], br.dP[:k + 1]) if k > 0 else None
            done = before + (ch.field_to_world(head.field(p6.K)) if head is not None else 0.0)
            xk, tk = cn.world_state(ch, br.taus[k], br.P[k], br.dP[k], dirn)
            t0 = time.perf_counter()
            c2, b2, info = steer.connect_world(xk, tk, task["x0"], task["t0"], task["target"] - done, p6.LIM, srng, K=p6.K, first=ch)
            rec["seconds_steering"] += time.perf_counter() - t0
            if info["charts_usable"] == 0:
                continue
            rec["connections"] += 1
            # what is asked against what a wire this short can give: a wire of length L at distance R gives at most K L / R^2
            gap = float(np.linalg.norm(xk - task["x0"]))
            Rm = min(np.linalg.norm(xk), np.linalg.norm(task["x0"]))
            rec.setdefault("asked_over_chord_bound", []).append(float(np.linalg.norm(task["target"] - done) / (p6.K * gap / Rm ** 2)))
            if b2 is None:
                continue
            rec["connections_within"] += 1
            if rec["closed"]:
                continue
            closed = pieces[:-1] + ([(ch, head)] if head is not None else []) + [(c2, b2)]
            v = p6.verify(closed, task)
            cert = [ce.certify_limits(ce.TauSpans(b, c), p6.LIM.R_min, p6.LIM.R_max, p6.LIM.kappa_max)["status"] for c, b in closed]
            ok = v["error_extrap"] < 1e-6 and v["closure_gap"] < 1e-8 and v["closure_angle"] < 1e-4 and all(s == "pass" for s in cert)
            if ok:
                rec.update(closed=True, certified=cert, n_pieces=len(closed), same_chart=bool(c2 is ch), **v,
                           circle_length=2 * np.pi * task["radius"],
                           geometry=[dict(axis=c.axis.tolist(), points=np.round(c.to_world(b.wire(b.sample_taus(8), order=0)[:, :, 0]), 4).tolist())
                                     for c, b in closed],
                           closing_piece=len(closed) - 1)
        if rec["closed"]:
            break
    return rec


def ring_one(idx, n_seg=12, attempts=40):
    """Close a coil by steering alone: waypoint states on the nominal circle,
    one connect_world per segment, each asked for its arc's own field plus a
    share of what the target adds; the last segment ends at the start state and
    takes the remainder, so the total is exact.  Retries jitter the waypoints
    and the shares."""
    import coilflat as cf
    rng = np.random.default_rng(9000 + idx)
    task = p6.make_task(rng)
    srng = np.random.default_rng(29000 + idx)
    b, a = task["axis"], task["radius"]
    u = task["x0"] / a
    w = np.cross(b, u)
    t_start = time.perf_counter()
    rec = dict(idx=idx, closed=False, attempts=0, solves=0, target=task["target"].tolist(), radius=a, n_seg=n_seg)
    extra = task["target"] - task["circle_field"]
    for att in range(attempts):
        rec["attempts"] += 1
        jit = 0.0 if att == 0 else 0.06
        phis = 2 * np.pi * np.arange(n_seg + 1) / n_seg
        if att:
            phis[1:-1] += srng.normal(size=n_seg - 1) * 0.08
        X, T = [task["x0"]], [task["t0"]]
        for ph in phis[1:-1]:
            rad = a * (1 + jit * srng.normal())
            x = rad * (np.cos(ph) * u + np.sin(ph) * w) + a * jit * srng.normal() * b
            t = -np.sin(ph) * u + np.cos(ph) * w + (jit * 2 * srng.normal()) * b
            X.append(x); T.append(t / np.linalg.norm(t))
        X.append(task["x0"]); T.append(task["t0"])
        shares = np.ones(n_seg) / n_seg if att == 0 else srng.dirichlet(np.ones(n_seg) * 3)
        pieces, done, ok = [], np.zeros(3), True
        for j in range(n_seg):
            if j < n_seg - 1:
                ph = np.linspace(phis[j], phis[j + 1], 400)
                arc = a * (np.cos(ph)[:, None] * u + np.sin(ph)[:, None] * w)
                f = cf.segment_field(arc[:-1], arc[1:], K=p6.K).sum(axis=0) + shares[j] * extra
            else:
                f = task["target"] - done
            ch, br, info = steer.connect_world(X[j], T[j], X[j + 1], T[j + 1], f, p6.LIM, srng, K=p6.K, n_charts=10)
            rec["solves"] += info["solves"]
            if br is None:
                ok = False
                rec.setdefault("failed_segment", []).append(j)
                break
            pieces.append((ch, br))
            done = done + f
        if not ok:
            continue
        v = p6.verify(pieces, task)
        cert = [ce.certify_limits(ce.TauSpans(bb, c), p6.LIM.R_min, p6.LIM.R_max, p6.LIM.kappa_max)["status"] for c, bb in pieces]
        if v["error_extrap"] < 1e-6 and v["closure_gap"] < 1e-8 and v["closure_angle"] < 1e-4 and all(s == "pass" for s in cert):
            rec.update(closed=True, n_pieces=len(pieces), circle_length=2 * np.pi * a, **v,
                       geometry=[dict(axis=c.axis.tolist(), points=np.round(c.to_world(bb.wire(bb.sample_taus(8), order=0)[:, :, 0]), 4).tolist())
                                 for c, bb in pieces],
                       start=[task["x0"].tolist(), task["t0"].tolist()])
            break
    rec["seconds"] = time.perf_counter() - t_start
    return rec


def main_ring(procs, n):
    from multiprocessing import Pool
    with Pool(procs) as pool:
        recs = pool.map(ring_one, range(n), chunksize=1)
    c = [r for r in recs if r["closed"]]
    tot = dict(tasks=n, closed=len(c), first_attempt=sum(r["attempts"] == 1 for r in c),
               median_seconds=float(np.median([r["seconds"] for r in c])) if c else None,
               median_attempts=float(np.median([r["attempts"] for r in c])) if c else None)
    if c:
        tot.update(worst_field_error=max(r["error_extrap"] for r in c), max_curvature=max(r["max_curvature"] for r in c),
                   median_length_over_circle=float(np.median([r["length"] / r["circle_length"] for r in c])),
                   min_self_distance=min(r["min_self_distance"] for r in c if r["min_self_distance"] is not None))
    path = os.path.join(RES, "r3_closed.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d.update(ring_summary=tot, ring_records=recs)
    json.dump(d, open(path, "w"))
    print("ring:", tot)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "ring":
        return main_ring(int(sys.argv[2]) if len(sys.argv) > 2 else 10, int(sys.argv[3]) if len(sys.argv) > 3 else 40)
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(procs) as pool:
        recs = pool.map(run_one, range(n), chunksize=1)
    tot = dict(tasks=n, chains=sum(r["chains"] for r in recs), connections=sum(r["connections"] for r in recs),
               within_limits=sum(r["connections_within"] for r in recs), tasks_closed=sum(r["closed"] for r in recs),
               wall=time.time() - t0)
    c = [r for r in recs if r["closed"]]
    if c:
        tot.update(worst_field_error=max(r["error_extrap"] for r in c), max_curvature=max(r["max_curvature"] for r in c),
                   median_length_over_circle=float(np.median([r["length"] / r["circle_length"] for r in c])),
                   min_self_distance=min(r["min_self_distance"] for r in c if r["min_self_distance"] is not None),
                   same_chart=sum(r["same_chart"] for r in c))
    ratios = [x for r in recs for x in r.get("asked_over_chord_bound", [])]
    tot["asked_over_chord_bound_median"] = float(np.median(ratios)) if ratios else None
    tot["asked_over_chord_bound_min"] = float(np.min(ratios)) if ratios else None
    path = os.path.join(RES, "r3_closed.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d.update(summary=tot, records=recs)
    json.dump(d, open(path, "w"))
    print(tot)


if __name__ == "__main__":
    main()
