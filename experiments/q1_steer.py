"""Q1: characterise linear steering (coilflat.steer.connect).

Problems come from "truth" pieces: random constant-P'' propagations from the
loop junction that meet the growth limits, so each problem has a known wire
that reaches its end state with its field.  A problem asks for a connection
from the truth piece's start state over the same tau span with the truth
field plus an offset of given size, with the end state either free or fixed
to the truth piece's.  Half the problems run the truth piece backwards, so
tau decreases along the wire.

Variants: knots, smoothness weight (integral of tau^power P''^2), two-stage
or alternating solves, and a scan over the end tau for free-end problems.
Reference: Gauss-Newton shooting on the truth piece's controls (chain.shoot),
free end only.

Usage: python3 experiments/q1_steer.py [n_truth]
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
from coilflat import chain as cn  # noqa: E402
from coilflat import junction as jn  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat import steer  # noqa: E402
from coilflat.charts import Chart  # noqa: E402
import m6_gluing as m6  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
K = 1.0
LIM = pl.Limits()
GROW = pl.Limits(R_min=0.65, R_max=3.0, kappa_max=5.0)
ZCHART = Chart(np.array([0.0, 0.0, 1.0]))
OFFSETS = (0.0, 0.02, 0.05, 0.1, 0.2)


def truth_piece(rng):
    """(taus, P, dP) of a random piece of 2 to 4 constant-P'' edges after 0 to 2 lead-in edges."""
    while True:
        tau, P, dP = m6.junction_state()
        P, dP = np.array(P, float), np.array(dP, float)
        lead, body = int(rng.integers(0, 3)), int(rng.integers(2, 5))
        taus, Ps, dPs, ok = [tau], [P], [dP], True
        for k in range(lead + body):
            for _ in range(30):
                dt, acc = jn.sample_step(taus[-1], 1.0, rng)
                e = jn.edge_from_root((taus[-1], Ps[-1], dPs[-1]), acc, dt)
                if e.limits_ok(GROW, per_interval=24) and np.abs(e.P).max() < 2.0:
                    break
            else:
                ok = False
                break
            taus.append(e.taus[1]); Ps.append(e.P[1]); dPs.append(e.dP[1])
        if ok:
            s = slice(lead, None)
            return np.array(taus[s]), np.array(Ps[s]), np.array(dPs[s])


def check(br):
    with np.errstate(all="ignore"):
        g = br.geometry_summary(per_interval=200)
    ok = bool(np.all(np.isfinite(g)) and g[0] >= LIM.R_min and g[1] <= LIM.R_max and g[2] <= LIM.kappa_max)
    return ok, g


def biot_savart_error(br, field):
    f = []
    for m in (300, 600):
        pts = br.wire(br.sample_taus(m), order=0)[:, :, 0]
        f.append(cf.segment_field(pts[:-1], pts[1:], K=K).sum(axis=0))
    return float(np.linalg.norm((4 * f[1] - f[0]) / 3 - field))


def run(n_truth=300, seed=0):
    rng = np.random.default_rng(seed)
    variants = [dict(name="two-stage, 4 knots", knots=4, power=0.0, rounds=1),
                dict(name="two-stage, 8 knots", knots=8, power=0.0, rounds=1),
                dict(name="alternating x6, 8 knots", knots=8, power=0.0, rounds=6),
                dict(name="two-stage, 8 knots, tau^4 weight", knots=8, power=4.0, rounds=1),
                dict(name="alternating x6, 8 knots, tau^4 weight", knots=8, power=4.0, rounds=6)]
    rows, examples = [], []
    for it in range(n_truth):
        taus, P, dP = truth_piece(rng)
        if it % 2 == 1:
            taus, P, dP = taus[::-1].copy(), P[::-1].copy(), dP[::-1].copy()
        truth = pl.TauBranch(taus, P, dP)
        f0 = truth.field(K)
        L0 = truth.axial_and_length(K)[1]
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        for off in OFFSETS:
            field = f0 + off * direction
            for fixed in (False, True):
                base = dict(truth=it, offset=off, fixed_end=fixed, decreasing=bool(it % 2), field_size=float(np.linalg.norm(f0)),
                            truth_length=L0, tau_ratio=float(max(taus[0], taus[-1]) / min(taus[0], taus[-1])))
                for v in variants:
                    kn = np.linspace(taus[0], taus[-1], v["knots"])
                    t0 = time.perf_counter()
                    br, info = steer.connect(kn, P[0], dP[0], field, P1=P[-1] if fixed else None, dP1=dP[-1] if fixed else None,
                                             K=K, power=v["power"], rounds=v["rounds"])
                    dt = time.perf_counter() - t0
                    ok, g = check(br)
                    ok = ok and info["residual"] < 1e-8
                    rows.append(dict(base, method=v["name"], ok=ok, seconds=dt, residual=info["residual"],
                                     rank_q=min(info["rank_q"]), rank_p=min(info["rank_p"]), kmax=float(g[2]), R_min=float(g[0]),
                                     R_max=float(g[1]), slope=float(np.abs(br.P).max()),
                                     length=br.axial_and_length(K)[1] if ok else None,
                                     bs_error=biot_savart_error(br, field) if ok and it < 40 else None))
                    if it < 12 and off in (0.0, 0.1) and v["name"] == "two-stage, 8 knots":
                        examples.append(dict(truth=it, offset=off, fixed_end=fixed, ok=ok, kmax=float(g[2]),
                                             truth_points=np.round(truth.wire(truth.sample_taus(12), order=0)[:, :, 0], 4).tolist(),
                                             points=np.round(br.wire(br.sample_taus(12), order=0)[:, :, 0], 4).tolist()))
                if not fixed:
                    # scan the end tau: the span is a free choice when the end is free
                    t0 = time.perf_counter()
                    best = None
                    for s in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0):
                        t_end = taus[0] + s * (taus[-1] - taus[0])
                        if t_end <= 0.03:
                            continue
                        br, info = steer.connect(np.linspace(taus[0], t_end, 8), P[0], dP[0], field, K=K, power=4.0, rounds=1)
                        ok, g = check(br)
                        ok = ok and info["residual"] < 1e-8
                        if ok and (best is None or br.axial_and_length(K)[1] < best[0]):
                            best = (br.axial_and_length(K)[1], g, br)
                    rows.append(dict(base, method="two-stage, 8 knots, tau^4 weight, best of 7 spans", ok=best is not None,
                                     seconds=time.perf_counter() - t0, length=best[0] if best else None,
                                     kmax=float(best[1][2]) if best else None,
                                     bs_error=biot_savart_error(best[2], field) if best and it < 40 else None))
                    # reference: shooting on the truth piece's controls
                    dts = np.abs(np.diff(taus))
                    accs = np.diff(dP, axis=0) / np.diff(taus)[:, None]
                    spec = [dict(chart=ZCHART, dts=list(dts), root=(taus[0], P[0], dP[0], float(np.sign(taus[-1] - taus[0]))))]
                    t0 = time.perf_counter()
                    out = cn.shoot(spec, accs, field, LIM, K=K)
                    rows.append(dict(base, method="shooting on the truth piece's controls", ok=out is not None,
                                     seconds=time.perf_counter() - t0,
                                     length=cn.chain_length(out, K) if out else None))
    return rows, examples


def summarise(rows):
    out = []
    methods = list(dict.fromkeys(r["method"] for r in rows))
    for m in methods:
        for fixed in (False, True):
            g = [r for r in rows if r["method"] == m and r["fixed_end"] == fixed]
            if not g:
                continue
            out.append(dict(method=m, fixed_end=fixed, ms=float(np.median([r["seconds"] for r in g]) * 1e3),
                            ok={str(o): float(np.mean([r["ok"] for r in g if r["offset"] == o])) for o in OFFSETS},
                            n=len(g) // len(OFFSETS),
                            worst_residual=max((r["residual"] for r in g if "residual" in r), default=None),
                            worst_bs=max((r["bs_error"] for r in g if r.get("bs_error") is not None), default=None),
                            min_rank_p=min((r["rank_p"] for r in g if "rank_p" in r), default=None),
                            min_rank_q=min((r["rank_q"] for r in g if "rank_q" in r), default=None)))
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rows, examples = run(n)
    S = summarise(rows)
    json.dump(dict(n_truth=n, offsets=OFFSETS, summary=S, examples=examples, rows=rows), open(os.path.join(RES, "q1_steer.json"), "w"))
    print(f"{n} truth pieces; share within limits by size of the field offset {OFFSETS}")
    for s in S:
        print(f"  {'fixed end' if s['fixed_end'] else 'free end ':9s} {s['method']:52s} " + " ".join(f"{s['ok'][str(o)]:.2f}" for o in OFFSETS)
              + f"  {s['ms']:.2f} ms" + (f"  residual<={s['worst_residual']:.0e}" if s["worst_residual"] is not None else "")
              + (f" BS<={s['worst_bs']:.0e}" if s["worst_bs"] is not None else "")
              + (f" rank q>={s['min_rank_q']:.1e} p>={s['min_rank_p']:.1e}" if s["min_rank_p"] is not None else ""))
    fs = [r["field_size"] for r in rows if r["method"] == S[0]["method"] and r["offset"] == 0 and not r["fixed_end"]]
    print(f"  truth field size median {np.median(fs):.3f} (range {min(fs):.3f} to {max(fs):.3f})")


if __name__ == "__main__":
    main()
