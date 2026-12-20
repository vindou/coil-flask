"""N4 part 2: a closed coil from glued tau-gauge pieces.

A closed wire must return to its start, so tau cannot be monotone along it.
Where tau turns back the tau gauge of that chart is singular (dP/dtau is
infinite), so the turn has to be made in another chart.

Construction (by interpolating a reference closed curve, not by search):
  reference  r(phi) = R(phi) (sin th cos phi, sin th sin phi, cos th),
             R(phi) = R0 (1 + eps cos phi): a non-planar loop around the z axis
  B1  z chart, phi in [d, pi - d]        tau increasing
  C1  chart 2 (axis tilted along travel) around phi = pi
  B2  z chart, phi in [pi + d, 2 pi - d] tau decreasing
  C2  chart 3 around phi = 0
Each piece is a C^1 cubic P(tau) through knots taken from the reference with
exact tangents, so junctions are continuous in position and tangent.

Then the field of the whole coil is moved onto a prescribed target by the
minimum-norm mode correction applied to B1 alone, which leaves all junctions
untouched.  Everything is verified by Biot-Savart on the closed polyline.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
from coilflat import planner as pl  # noqa: E402
from coilflat.charts import Chart  # noqa: E402

K = 1.0
TH = np.deg2rad(50.0)
R0, EPS, D = 1.6, 0.25, 0.7
RES = os.path.join(os.path.dirname(__file__), "results")


def ref(phi, order=0):
    """Reference curve and its first two phi-derivatives."""
    phi = np.atleast_1d(phi)
    R = R0 * (1 + EPS * np.cos(phi)); R1 = -R0 * EPS * np.sin(phi); R2 = -R0 * EPS * np.cos(phi)
    c, s = np.cos(phi), np.sin(phi)
    n = np.stack([np.sin(TH) * c, np.sin(TH) * s, np.full_like(phi, np.cos(TH))], axis=1)
    n1 = np.stack([-np.sin(TH) * s, np.sin(TH) * c, np.zeros_like(phi)], axis=1)
    n2 = np.stack([-np.sin(TH) * c, -np.sin(TH) * s, np.zeros_like(phi)], axis=1)
    r = R[:, None] * n
    r1 = R1[:, None] * n + R[:, None] * n1
    r2 = R2[:, None] * n + 2 * R1[:, None] * n1 + R[:, None] * n2
    return r, r1, r2


def ref_metrics(n=4000):
    phi = np.linspace(0, 2 * np.pi, n + 1)
    r, r1, r2 = ref(phi)
    sp = np.linalg.norm(r1, axis=1)
    kap = np.linalg.norm(np.cross(r1, r2), axis=1) / sp ** 3
    L = np.trapezoid(sp, phi)
    return L, kap.max(), cf.segment_field(r[:-1], r[1:], K=K).sum(axis=0)


def piece(chart, phi0, phi1, n_knots):
    """Tau-gauge branch in `chart` through knots on the reference, uniform in tau."""
    def state(phi):
        r, r1, _ = ref(phi)
        t = r1[0] / np.linalg.norm(r1[0])
        return chart.root(r[0], t)

    tau_a, tau_b = state(phi0)[0], state(phi1)[0]
    # invert tau(phi) on the interval by bisection (tau is monotone there)
    taus = np.linspace(tau_a, tau_b, n_knots)
    phis = [phi0]
    for tv in taus[1:-1]:
        lo, hi = phi0, phi1
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (state(mid)[0] - tv) * (tau_b - tau_a) < 0:
                lo = mid
            else:
                hi = mid
        phis.append(0.5 * (lo + hi))
    phis.append(phi1)
    st = [state(p) for p in phis]
    dirs = {s[3] for s in st}
    if len(dirs) != 1 or np.any(np.diff([s[0] for s in st]) * (tau_b - tau_a) <= 0):
        raise ValueError("tau is not monotone on this piece in this chart")
    return pl.TauBranch([s[0] for s in st], [s[1] for s in st], [s[2] for s in st])


def cap_chart(phi_mid, half=D, n_try=600, seed=0):
    """Chart for the piece around phi_mid, where the z chart's tau turns back.

    Searched, not derived: among random axes, keep the one in which tau stays
    monotone over the piece with the most even rate (largest ratio of smallest
    to largest |dtau/ds|) and |P| stays moderate."""
    rng = np.random.default_rng(seed)
    phis = np.linspace(phi_mid - half, phi_mid + half, 25)
    r, r1, _ = ref(phis)
    tan = r1 / np.linalg.norm(r1, axis=1)[:, None]
    best, best_score = None, -1.0
    for _ in range(n_try):
        e = rng.normal(size=3)
        e /= np.linalg.norm(e)
        ch = Chart(e)
        xc, tc = ch.to_chart(r), ch.to_chart(tan)
        if np.any(xc[:, 2] <= 0.3 * np.linalg.norm(xc, axis=1)):
            continue
        R = np.linalg.norm(xc, axis=1)
        rate = 2 * xc[:, 2] * tc[:, 2] / R ** 3 - 3 * xc[:, 2] ** 2 * np.sum(xc * tc, axis=1) / R ** 5
        if not (np.all(rate > 0) or np.all(rate < 0)):
            continue
        score = np.abs(rate).min() / np.abs(rate).max()
        if score > best_score:
            best, best_score = ch, score
    if best is None:
        raise ValueError("no chart found for the cap")
    return best


def build():
    zc = Chart([0, 0, 1])
    c1, c2 = cap_chart(np.pi), cap_chart(0.0)
    pieces = [
        ("B1", zc, piece(zc, D, np.pi - D, 12)),
        ("C1", c1, piece(c1, np.pi - D, np.pi + D, 9)),
        ("B2", zc, piece(zc, np.pi + D, 2 * np.pi - D, 12)),
        ("C2", c2, piece(c2, -D, D, 9)),
    ]
    return pieces


def world_points(chart, br, per):
    return chart.to_world(br.wire(br.sample_taus(per), order=0)[:, :, 0])


def closed_polyline(pieces, per):
    pts = [world_points(c, b, per) for _, c, b in pieces]
    return np.vstack([p[:-1] for p in pts] + [pts[0][:1]])


def closed_form_field(pieces):
    return sum(c.field_to_world(b.field(K)) for _, c, b in pieces)


def bs_field(pieces):
    f = []
    for per in (200, 400):
        p = closed_polyline(pieces, per)
        f.append(cf.segment_field(p[:-1], p[1:], K=K).sum(axis=0))
    return f[0], f[1], (4 * f[1] - f[0]) / 3


def junction_report(pieces):
    out = []
    for i in range(len(pieces)):
        na, ca, ba = pieces[i]
        nb, cb, bb = pieces[(i + 1) % len(pieces)]
        ra = ba.wire(ba.taus[-1:], order=2)[0]
        rb = bb.wire(bb.taus[:1], order=2)[0]
        xa, xb = ca.to_world(ra[:, 0]), cb.to_world(rb[:, 0])
        ta, tb = ca.to_world(ra[:, 1]), cb.to_world(rb[:, 1])
        ta = ta / np.linalg.norm(ta) * np.sign(ba.taus[-1] - ba.taus[0])
        tb = tb / np.linalg.norm(tb) * np.sign(bb.taus[-1] - bb.taus[0])
        ka = cf.wire_speed_curvature(ra[None])[1][0]
        kb = cf.wire_speed_curvature(rb[None])[1][0]
        out.append(dict(junction=f"{na}->{nb}", gap=float(np.linalg.norm(xa - xb)),
                        tangent_angle_deg=float(np.degrees(np.arccos(np.clip(ta @ tb, -1, 1)))),
                        curvature_before=float(ka), curvature_after=float(kb)))
    return out


def correct_all(pieces, target, n_modes=3, iters=15, tol=1e-11, max_coef=3.0):
    """Minimum-norm mode correction spread over every piece (each in its own
    chart) that puts the coil's total field on `target`.  Modes vanish with
    zero slope at the ends of each piece, so all junctions are untouched."""
    m = len(pieces)
    coef = np.zeros((m, n_modes, 2))

    def apply(cf_):
        return [(n, c, pl.apply_modes(b, cf_[i])) for i, (n, c, b) in enumerate(pieces)]

    for _ in range(iters):
        cur = apply(coef)
        f = closed_form_field(cur)
        res = target - f
        if np.linalg.norm(res) < tol:
            return cur, float(np.abs(coef).max())
        J = np.zeros((3, coef.size))
        h = 1e-6
        for j in range(coef.size):
            d = np.zeros(coef.size)
            d[j] = h
            J[:, j] = (closed_form_field(apply(coef + d.reshape(coef.shape))) - f) / h
        coef = coef + (np.linalg.pinv(J) @ res).reshape(coef.shape)
        if not np.all(np.isfinite(coef)) or np.abs(coef).max() > max_coef:
            return None, float(np.abs(coef).max())
    return None, float(np.abs(coef).max())


def main(save=True):
    L_ref, k_ref, f_ref = ref_metrics()
    pieces = build()
    out = dict(reference=dict(length=float(L_ref), max_curvature=float(k_ref), field=f_ref.tolist()))
    lens = {n: b.axial_and_length(K)[1] for n, _, b in pieces}
    kmax = {n: float(b.geometry_summary(40)[2]) for n, _, b in pieces}
    f1, f2, fx = bs_field(pieces)
    fc = closed_form_field(pieces)
    out["glued"] = dict(length=float(sum(lens.values())), piece_lengths=lens, piece_max_curvature=kmax,
                        field_closed_form=fc.tolist(), field_biot_savart=fx.tolist(),
                        closed_form_vs_bs=float(np.linalg.norm(fc - fx)),
                        bs_refinement=[float(np.linalg.norm(f1 - fx)), float(np.linalg.norm(f2 - fx))],
                        junctions=junction_report(pieces),
                        tau_span={n: [float(b.taus[0]), float(b.taus[-1])] for n, _, b in pieces})
    # move the coil's field onto prescribed targets of growing offset
    shift = np.array([0.03, -0.02, 0.04])
    out["corrections"] = []
    keep = None
    for s in (0.25, 0.5, 1.0, 2.0):
        target = fc + s * shift
        new, cmax = correct_all(pieces, target)
        rec = dict(offset=float(np.linalg.norm(s * shift)), target=target.tolist(), largest_coefficient=cmax, solved=new is not None)
        if new is not None:
            g1, g2, gx = bs_field(new)
            rec.update(error_raw=[float(np.linalg.norm(g1 - target)), float(np.linalg.norm(g2 - target))],
                       error_extrap=float(np.linalg.norm(gx - target)),
                       length=float(sum(b.axial_and_length(K)[1] for _, _, b in new)),
                       max_curvature=float(max(b.geometry_summary(40)[2] for _, _, b in new)),
                       R_min=float(min(b.geometry_summary(40)[0] for _, _, b in new)),
                       worst_junction_gap=float(max(j["gap"] for j in junction_report(new))),
                       worst_junction_angle=float(max(j["tangent_angle_deg"] for j in junction_report(new))))
            if rec["max_curvature"] <= 10.0 and rec["R_min"] >= 0.5:
                keep = (new, rec)
        out["corrections"].append(rec)
    if save:
        phi = np.linspace(0, 2 * np.pi, 161)
        out["reference_points"] = np.round(ref(phi)[0], 4).tolist()
        shown = keep[0] if keep else pieces
        out["shown"] = keep[1] if keep else None
        out["geometry"] = [dict(name=n, axis=c.axis.tolist(),
                                points=np.round(world_points(c, b, 12), 4).tolist()) for n, c, b in shown]
        os.makedirs(RES, exist_ok=True)
        json.dump(out, open(os.path.join(RES, "n4_closed_coil.json"), "w"))
    return out


if __name__ == "__main__":
    o = main()
    r, g = o["reference"], o["glued"]
    print(f"reference: length {r['length']:.4f}, max curvature {r['max_curvature']:.3f}, field {np.round(r['field'], 5)}")
    print(f"glued:     length {g['length']:.4f}, max curvature by piece {({k: round(v, 3) for k, v in g['piece_max_curvature'].items()})}")
    print(f"           tau span by piece {({k: [round(x, 3) for x in v] for k, v in g['tau_span'].items()})}")
    print(f"           field closed form vs Biot-Savart: diff {g['closed_form_vs_bs']:.1e}; refinement {g['bs_refinement']}")
    for j in g["junctions"]:
        print("   ", {k: (round(v, 4) if isinstance(v, float) and v > 1e-6 else v) for k, v in j.items()})
    for c in o["corrections"]:
        print({k: (round(v, 4) if isinstance(v, float) and abs(v) > 1e-3 else v) for k, v in c.items() if k != "target"})
