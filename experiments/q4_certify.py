"""Q4: certified geometry and a lead with a valid bend, applied to finished designs.

For each of the 120 targets and each method (chained planner with steering;
gradient spline optimisation refitted as a spline), three designs:
  planned    as the method returns it (passes the sampled common requirements)
  shortened  after the method's shortening step (Q3)
  filleted   the planned design re-solved so that the total field is right when
             the lead leaves through a circular bend of radius 0.125 (curvature
             8) into the radial direction, instead of a kink

Each is put through the certified checks of coilflat.certify:
  limits     distance from A and curvature over the whole wire
  clearance  wire to itself, to the loop, and to the lead (kinked radial lead for
             planned and shortened, bend plus radial lead for filleted)

Usage: python3 experiments/q4_certify.py [processes] [chained|gradient|all] [limit]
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
import coilflat as cf  # noqa: E402
from coilflat import certify as ce  # noqa: E402
from coilflat import chain as cn  # noqa: E402
from coilflat import multishoot as ms  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.fair import fair_check  # noqa: E402
import m6_gluing as m6  # noqa: E402
import n3_baselines as n3  # noqa: E402
import p1_chain as p1  # noqa: E402
import p3_fair as p3  # noqa: E402
import p4_clearance as p4  # noqa: E402
import q3_length as q3  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
K = 1.0
LIM = pl.Limits()
RHO = 0.125                      # bend radius of the lead: curvature 8, inside the limit of 10
SHORTEN_SECONDS = float(os.environ.get("Q4_SHORTEN_SECONDS", 40.0))


def _combine(parts):
    st = [p["status"] for p in parts]
    status = "fail" if "fail" in st else ("undecided" if "undecided" in st else "pass")
    return dict(status=status, why=",".join(sorted({p["why"] for p in parts if p["why"]})),
                kappa_bound=max((p.get("kappa_bound", 0.0) for p in parts), default=0.0),
                boxes=sum(p.get("boxes", 0) for p in parts), depth=max((p.get("depth", 0) for p in parts), default=0))


def certify_design(spans, end, tangent, lead="kink"):
    """Certified limits and clearance of a wire given as a list of span objects."""
    t0 = time.perf_counter()
    lim = _combine([ce.certify_limits(s, LIM.R_min, LIM.R_max, LIM.kappa_max) for s in spans])
    t1 = time.perf_counter()
    if lead == "kink":
        tail_fn = lambda: ce.radial_lead(end)                                   # noqa: E731
    else:
        f = ce.fillet_lead(end, tangent, RHO)
        tail_fn = lambda: (f["points"], f["step"])                              # noqa: E731
    clr = ce.certify_clearance_refined(spans, tail_fn, max_arcs=2000)
    ok = lim["status"] == "pass" and clr["status"] == "pass"
    return dict(limits=lim["status"], limits_why=lim["why"], kappa_bound=lim["kappa_bound"], boxes=lim["boxes"], depth=lim["depth"],
                clearance=clr["status"], clearance_why=clr["why"], subarcs=clr.get("subarcs"), certified=bool(ok),
                seconds_limits=t1 - t0, seconds_clearance=time.perf_counter() - t1)


def total_field_error(wire_points_fn, end, tangent, target):
    """Biot-Savart on loop + wire + bend + radial lead as one polyline model, at two resolutions."""
    tot = []
    for m in (400, 800):
        f = ce.fillet_lead(end, tangent, RHO, step=2.0 / m / 10)
        tail = f["points"]
        tot.append(p1.bs(m6.loop_points(8 * m)) + p1.bs(wire_points_fn(m)) + p1.bs(tail))
    goal = m6.LOOP_FIELD + target
    return float(np.linalg.norm(tot[1] - goal)), float(np.linalg.norm((4 * tot[1] - tot[0]) / 3 - goal))


# ------------------------------------------------------------ chained

def chain_spans(pieces):
    return [ce.TauSpans(b, c) for c, b in pieces]


def chain_end(pieces):
    c, b = pieces[-1]
    return cn.world_state(c, b.taus[-1], b.P[-1], b.dP[-1], np.sign(b.taus[-1] - b.taus[0]))


def chained_one(args):
    idx, target, budget = args
    target = np.asarray(target, float)

    def accept(pieces):
        return fair_check(cn.chain_points(pieces, per_interval=60))[0]

    par = cn.ChainParams(accept=accept, clearance=p4.make_clearance(), steer=True)
    pieces, st = p1.solve(target, seed=4000 + idx, total_time=budget, par=par)
    rec = dict(idx=idx, target=target.tolist(), solved=pieces is not None)
    if pieces is None:
        return rec
    x, t = chain_end(pieces)
    rec["planned"] = certify_design(chain_spans(pieces), x, t)
    rec["planned"]["sampled_kappa"] = float(max(b.geometry_summary(per_interval=200)[2] for _, b in pieces))
    # shortened
    sp = ms.shorten(pieces, target, LIM, K=K, accept=accept, length_weight=1.0, time_limit=SHORTEN_SECONDS)
    if sp is not None:
        xs, ts = chain_end(sp)
        rec["shortened"] = certify_design(chain_spans(sp), xs, ts)
        rec["shortened"]["sampled_kappa"] = float(max(b.geometry_summary(per_interval=200)[2] for _, b in sp))
        rec["shortened"]["length"] = cn.chain_length(sp, K)
    # filleted: re-solve with the bend's field taken off the target, to a fixed point
    f = ce.fillet_lead(x, t, RHO)
    rec["bend"] = dict(angle=f["angle"], field=float(np.linalg.norm(f["field"])), relative=float(np.linalg.norm(f["field"]) / np.linalg.norm(target)))
    # the wire and the bend solved together: the bend's field is part of the field condition
    def bend_field(xe, te):
        ff = ce.fillet_lead(xe, te, RHO, step=0.02)
        return K * ff["field"] if ff is not None else np.full(3, np.nan)

    pb = ms.Problem(pieces, target, LIM, K=K, end_field=bend_field)
    info = {}
    ok = bool(pb.solve(time_limit=20.0, info=info))
    cur, it = pb.pieces(), info.get("iterations", 0)
    rec["filleted_why"] = info.get("why")
    rec["filleted"] = dict(converged=ok, iterations=it + 1)
    if ok:
        x2, t2 = chain_end(cur)
        rec["filleted"].update(certify_design(chain_spans(cur), x2, t2, lead="bend"))
        e2, ex = total_field_error(lambda m: cn.chain_points(cur, per_interval=m), x2, t2, target)
        rec["filleted"].update(error_2n=e2, error_extrap=ex, length=cn.chain_length(cur, K),
                               geometry=p1.geometry(cur), bend_points=np.round(ce.fillet_lead(x2, t2, RHO, step=0.01)["arc_points"], 4).tolist())
    rec["length"] = cn.chain_length(pieces, K)
    return rec


# ------------------------------------------------------------ gradient

def spline_spans(x):
    free, lam = x[1:], abs(x[0]) + 0.05
    ctrl = np.vstack([n3.R0, n3.R0 + lam * n3.T0, free.reshape(-1, 3)])
    n_ctrl = len(ctrl)
    knots = np.concatenate([np.zeros(3), np.linspace(0, 1, n_ctrl - 3 + 1), np.ones(3)])
    return [ce.WorldSpans.from_bspline(knots, ctrl)]


def spline_end(x):
    pts = q3.curve(x, 4001)
    t = pts[-1] - pts[-2]
    return pts[-1], t / np.linalg.norm(t)


def accept_limits(x):
    L, kap, R = q3.geometry(q3.curve(x, 400))
    return bool(kap.max() <= LIM.kappa_max and R.min() >= LIM.R_min and R.max() <= LIM.R_max)


def gradient_one(args):
    idx, target, budget = args
    target = np.asarray(target, float)
    r = p3.run_gradient((idx, list(target), budget))
    rec = dict(idx=idx, target=target.tolist(), solved=r["solved"])
    if not r["solved"]:
        return rec
    accept = lambda pts: fair_check(pts)[0]                                  # noqa: E731
    x = q3.shorten_spline(np.array(r["points"]), target, accept, rounds=0, time_limit=20.0)
    rec["refit"] = x is not None
    if x is None:
        return rec
    e, t = spline_end(x)
    rec["planned"] = certify_design(spline_spans(x), e, t)
    rec["planned"]["sampled_kappa"] = float(q3.geometry(q3.curve(x, 400))[1].max())
    rec["length"] = float(q3.geometry(q3.curve(x, 1600))[0])
    xs = q3.shorten_spline(q3.curve(x, 400), target, accept, time_limit=SHORTEN_SECONDS)
    if xs is not None:
        es, ts = spline_end(xs)
        rec["shortened"] = certify_design(spline_spans(xs), es, ts)
        rec["shortened"]["sampled_kappa"] = float(q3.geometry(q3.curve(xs, 400))[1].max())
        rec["shortened"]["length"] = float(q3.geometry(q3.curve(xs, 1600))[0])
    f = ce.fillet_lead(e, t, RHO)
    rec["bend"] = dict(angle=f["angle"], field=float(np.linalg.norm(f["field"])), relative=float(np.linalg.norm(f["field"]) / np.linalg.norm(target)))
    def bend_field(xx):
        ee, tt = spline_end(xx)
        ff = ce.fillet_lead(ee, tt, RHO, step=0.02)
        return K * ff["field"] if ff is not None else np.full(3, np.nan)

    cur, ok = q3._lm(x.copy(), target, 0.0, 120, 1e-10, time.time() + 20.0, extra=bend_field)
    ok = bool(ok and accept_limits(cur))
    it = 0
    rec["filleted"] = dict(converged=ok, iterations=it + 1)
    if ok:
        e2, t2 = spline_end(cur)
        rec["filleted"].update(certify_design(spline_spans(cur), e2, t2, lead="bend"))
        a, b = total_field_error(lambda m: q3.curve(cur, 4 * m), e2, t2, target)
        rec["filleted"].update(error_2n=a, error_extrap=b, length=float(q3.geometry(q3.curve(cur, 1600))[0]),
                               points=np.round(q3.curve(cur, 150), 4).tolist(),
                               bend_points=np.round(ce.fillet_lead(e2, t2, RHO, step=0.01)["arc_points"], 4).tolist())
    return rec


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
    n2 = json.load(open(os.path.join(RES, "n2_reach.json")))
    jobs = [(r["idx"], r["target"], n2["budget"]) for r in n2["records"][:limit]]
    path = os.path.join(RES, "q4_certify.json")
    out = json.load(open(path)) if os.path.exists(path) and limit > 1000 else {}
    from multiprocessing import Pool
    with Pool(procs) as pool:
        for name, fn in (("chained", chained_one), ("gradient", gradient_one)):
            if part not in (name, "all"):
                continue
            recs = pool.map(fn, jobs, chunksize=1)
            out[name] = recs
            if limit > 1000:
                json.dump(out, open(path, "w"))
            s = [r for r in recs if r.get("planned")]
            line = f"{name}: {len(s)} designs"
            for stage in ("planned", "shortened", "filleted"):
                g = [r[stage] for r in s if r.get(stage) and "certified" in r[stage]]
                if g:
                    line += (f" | {stage}: {len(g)} checked, certified {sum(x['certified'] for x in g)}, limits "
                             f"{sum(x['limits'] == 'pass' for x in g)}/{sum(x['limits'] == 'fail' for x in g)}/{sum(x['limits'] == 'undecided' for x in g)}"
                             f" (pass/fail/undecided), clearance {sum(x['clearance'] == 'pass' for x in g)}/{sum(x['clearance'] == 'fail' for x in g)}/"
                             f"{sum(x['clearance'] == 'undecided' for x in g)}")
            print(line, flush=True)
    return out


if __name__ == "__main__":
    main()
