"""M6: gluing edge types into one design.

Design: one circular turn about A in the x-z plane (a planar arc through A:
singular for the field-curve chart, and crossing z = 0 where the tau gauge
ends), joined tangent-continuously to a tau-gauge segment, finished with a
radial lead.  Target: a full field vector B_d at A.

  loop      exact field  K * angle / radius  along the plane normal
  segment   P(tau) is a C^1 cubic spline through knots.  The transverse field
            (b_x, b_y) is linear in the interior knots, so it is made exact by
            a closed-form correction.  The axial field b_z is a quadrature,
            met by a 1-D search over the twist of the knot sequence.
  lead      radial, no field

Everything is then checked by Biot-Savart on a polyline of the whole wire.

A first version used a single quintic connection carrying the whole
transverse field.  It never met the bend limit (minimum curvature over 60
sampled end states: 13, median 464, limit 10): the field demanded exceeded
what that length of wire can produce, so the path had to swing violently.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
import m4c_tau_gauge as tg  # noqa: E402
from m2_validity import R_MIN, R_MAX, KAPPA_MAX  # noqa: E402

K = 1.0
A_RADIUS = 2.0
THETA0 = np.deg2rad(40.0)       # junction: angle from the z axis, in the x-z plane


# ------------------------------------------------------------- edge types

def loop_points(n):
    """One turn in the x-z plane, starting and ending at the junction,
    traversed with theta decreasing (towards the +z axis first)."""
    th = THETA0 - np.linspace(0.0, 2 * np.pi, n + 1)
    return A_RADIUS * np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)


LOOP_FIELD = np.array([0.0, -K * 2 * np.pi / A_RADIUS, 0.0])    # exact
LOOP_TANGENT = np.array([-np.cos(THETA0), 0.0, np.sin(THETA0)])  # at the junction


def junction_state():
    """tau, P and dP/dtau of the loop at the junction (so the segment leaves
    tangentially)."""
    tau0 = np.cos(THETA0) ** 2 / A_RADIUS
    P0 = np.array([np.tan(THETA0), 0.0])
    dP = np.array([-A_RADIUS / (2 * np.sin(THETA0) * np.cos(THETA0) ** 3), 0.0])
    return tau0, P0, dP


def boundary_terms(r):
    R = np.linalg.norm(r)
    return np.array([r[1] * r[2], r[0] * r[2]]) / R ** 3      # (y z / R^3, x z / R^3)


def end_position(tau1, P1):
    return tg.wire_from_P(np.array([tau1]), P1[None, :, None])[0, :, 0]


class SplineP:
    """P(tau) as a C^1 piecewise-cubic Hermite spline through knots.

    The wire is tangent-continuous with curvature jumps at the knots.  The
    slope at the first knot is prescribed (junction tangent); the others are
    finite differences of the knot values, so everything is linear in them.
    """

    def __init__(self, taus, P, dP0):
        self.taus = np.asarray(taus, dtype=float)
        self.P = np.asarray(P, dtype=float)           # (M+1, 2)
        m = np.zeros_like(self.P)
        m[0] = dP0
        m[1:-1] = (self.P[2:] - self.P[:-2]) / (self.taus[2:] - self.taus[:-2])[:, None]
        m[-1] = (self.P[-1] - self.P[-2]) / (self.taus[-1] - self.taus[-2])
        self.m = m

    def Y_increment(self):
        h = np.diff(self.taus)[:, None]
        return np.sum(0.5 * h * (self.P[:-1] + self.P[1:])
                      + h ** 2 / 12.0 * (self.m[:-1] - self.m[1:]), axis=0)

    def derivs(self, tau):
        """P and its first three derivatives at tau: (N, 2, 4)."""
        tau = np.atleast_1d(tau)
        i = np.clip(np.searchsorted(self.taus, tau, side="right") - 1, 0, len(self.taus) - 2)
        h = (self.taus[i + 1] - self.taus[i])[:, None]
        u = ((tau - self.taus[i])[:, None]) / h
        p0, p1, m0, m1 = self.P[i], self.P[i + 1], self.m[i] * h, self.m[i + 1] * h
        a = 2 * p0 - 2 * p1 + m0 + m1
        b = -3 * p0 + 3 * p1 - 2 * m0 - m1
        out = np.zeros((len(tau), 2, 4))
        out[:, :, 0] = ((a * u + b) * u + m0) * u + p0
        out[:, :, 1] = ((3 * a * u + 2 * b) * u + m0) / h
        out[:, :, 2] = (6 * a * u + 2 * b) / h ** 2
        out[:, :, 3] = 6 * a / h ** 3
        return out

    def wire(self, tau, order=2):
        return tg.wire_from_P(np.atleast_1d(tau), self.derivs(tau)[:, :, : order + 1])

    def sample_taus(self, per_interval):
        parts = [np.linspace(a, b, per_interval, endpoint=False)
                 for a, b in zip(self.taus[:-1], self.taus[1:])]
        return np.concatenate(parts + [self.taus[-1:]])


def axial_field(sp, order=10):
    x, wq = np.polynomial.legendre.leggauss(order)
    a, b = sp.taus[:-1], sp.taus[1:]
    h = 0.5 * (b - a)
    t = ((0.5 * (a + b))[:, None] + h[:, None] * x[None, :]).ravel()
    rd = sp.wire(t, order=1)
    r, r1 = rd[:, :, 0], rd[:, :, 1]
    f = K * (r[:, 0] * r1[:, 1] - r[:, 1] * r1[:, 0]) / np.linalg.norm(r, axis=1) ** 3
    return float(np.sum((f.reshape(len(a), order) @ wq) * h))


def transverse_field(sp):
    """(b_x, b_y) of the segment from the closed form, theory.md (3.7)."""
    dYq, dYp = sp.Y_increment()
    d = (boundary_terms(end_position(sp.taus[-1], sp.P[-1]))
         - boundary_terms(end_position(sp.taus[0], sp.P[0])))
    return np.array([K * dYp - K * d[0], -K * dYq + K * d[1]])


def spline_ok(sp):
    with np.errstate(all="ignore"):
        rd = sp.wire(sp.sample_taus(40), order=2)
        R = np.linalg.norm(rd[:, :, 0], axis=1)
        kw = cf.wire_speed_curvature(rd)[1]
        return bool(np.all(np.isfinite(kw)) and R.min() >= R_MIN and R.max() <= R_MAX
                    and kw.max() <= KAPPA_MAX)


# ---------------------------------------------------------------- planner

def guide_knots(tau_end, rho_end, gamma, M=24):
    """Knots of a smooth base curve P(tau), uniform in tau.

    |P| follows a cubic from the junction value and slope to rho_end with zero
    slope; the azimuth winds as gamma * u^2 (u = normalised tau), so the wire
    leaves the loop tangentially whatever gamma is.
    """
    tau0, P0, dP0 = junction_state()
    taus = np.linspace(tau0, tau_end, M + 1)
    u = (taus - tau0) / (tau_end - tau0)
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1
    h10 = u ** 3 - 2 * u ** 2 + u
    h01 = -2 * u ** 3 + 3 * u ** 2
    rho = P0[0] * h00 + (tau_end - tau0) * dP0[0] * h10 + rho_end * h01
    phi = gamma * u ** 2
    return taus, rho[:, None] * np.stack([np.cos(phi), np.sin(phi)], axis=1)


def build(params, transverse):
    """Guide knots, then a smooth closed-form correction of the interior knots
    that makes the transverse field exact (it is linear in the knots)."""
    _, _, dP0 = junction_state()
    taus, P = guide_knots(*params)
    if np.any(np.diff(taus) <= 0):
        return None
    M = len(taus) - 1
    sp = SplineP(taus, P, dP0)
    f = np.arange(M + 1) / M
    g = np.sin(np.pi * f) ** 2                         # vanishes smoothly at both ends
    base = sp.Y_increment()
    shifted = P.copy()
    shifted[:, 0] += g
    gain = SplineP(taus, shifted, dP0).Y_increment()[0] - base[0]   # dY per unit of correction
    need = transverse - transverse_field(sp)            # (b_x, b_y) still missing
    dY = np.array([-need[1] / K, need[0] / K])          # (dYq, dYp)
    return SplineP(taus, P + g[:, None] * dY[None, :] / gain, dP0)


def plan(target, rng, max_tries=300):
    """Sample the base curve's end tau and end |P|; for each sample search
    the winding gamma so that the axial field matches.  The
    transverse field is exact for every candidate, so only one scalar is ever
    searched."""
    seg_target = target - LOOP_FIELD
    for tried in range(1, max_tries + 1):
        tau_end = junction_state()[0] * rng.uniform(1.4, 3.0)
        rho_end = rng.uniform(0.1, 0.7)

        def resid(gamma):
            sp = build((tau_end, rho_end, gamma), seg_target[:2])
            return np.nan if sp is None else axial_field(sp) - seg_target[2]

        gammas = np.linspace(-3 * np.pi, 3 * np.pi, 49)
        vals = np.array([resid(gm) for gm in gammas])
        for i in np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]:
            lo, hi, flo = gammas[i], gammas[i + 1], vals[i]
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                fm = resid(mid)
                if np.sign(fm) == np.sign(flo):
                    lo, flo = mid, fm
                else:
                    hi = mid
            sp = build((tau_end, rho_end, 0.5 * (lo + hi)), seg_target[:2])
            if sp is not None and abs(axial_field(sp) - seg_target[2]) < 1e-9 and spline_ok(sp):
                return sp, tried
    return None, max_tries


# ----------------------------------------------------------- verification

def whole_wire(sp, n):
    loop = loop_points(n)
    seg = sp.wire(sp.sample_taus(max(n // (len(sp.taus) - 1), 2)), order=0)[:, :, 0]
    end = seg[-1]
    lead = end[None, :] * np.linspace(1.0, 6.0 / np.linalg.norm(end), 5)[:, None]
    return loop, seg, lead


def biot_savart(points):
    return cf.segment_field(points[:-1], points[1:], K=K).sum(axis=0)


def verify(sp, target):
    out = {}
    fields = []
    for n in (4000, 8000):
        loop, seg, lead = whole_wire(sp, n)
        fields.append((biot_savart(loop), biot_savart(seg), biot_savart(lead)))
    (l1, s1, d1), (l2, s2, d2) = fields
    total1, total2 = l1 + s1 + d1, l2 + s2 + d2
    out["loop_field_error"] = np.linalg.norm(l2 - LOOP_FIELD)
    out["lead_field"] = np.linalg.norm(d2)
    out["segment_field_biot_savart"] = (4 * s2 - s1) / 3
    out["segment_field_closed_form"] = np.append(transverse_field(sp), axial_field(sp))
    out["total_error_n"] = np.linalg.norm(total1 - target)
    out["total_error_2n"] = np.linalg.norm(total2 - target)
    out["total_error_extrap"] = np.linalg.norm((4 * total2 - total1) / 3 - target)
    loop, seg, _ = whole_wire(sp, 8000)
    rd = sp.wire(sp.taus[:1], order=3)                    # r and three derivatives in tau
    tan = rd[0, :, 1] / np.linalg.norm(rd[0, :, 1])
    out["junction_gap"] = np.linalg.norm(seg[0] - loop[-1])
    out["junction_tangent_angle_deg"] = np.degrees(np.arccos(np.clip(tan @ LOOP_TANGENT, -1, 1)))
    out["curvature_loop"] = 1.0 / A_RADIUS
    out["curvature_segment_at_junction"] = cf.wire_speed_curvature(rd)[1][0]
    bd = cf.field_jet_from_wire(rd)
    b1, b2 = bd[0, :, 0], bd[0, :, 1]
    out["field_curve_regularity_segment_side"] = np.linalg.norm(np.cross(b1, b2)) / (
        np.linalg.norm(b1) * np.linalg.norm(b2))
    out["field_curve_torsion_segment_side"] = cf.frenet(bd)[2][0]
    out["distance_at_junction"] = np.linalg.norm(rd[0, :, 0])
    rs = sp.wire(sp.sample_taus(40), order=2)
    out["segment_length"] = np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()
    R = np.linalg.norm(rs[:, :, 0], axis=1)
    out["segment_R_range"] = (R.min(), R.max())
    out["segment_max_curvature"] = cf.wire_speed_curvature(rs)[1].max()
    out["length_bound"] = R.min() ** 2 * np.linalg.norm(out["segment_field_closed_form"]) / K
    return out


def main(seed=0, offset=(-0.08, -0.33, 0.10), quiet=False):
    rng = np.random.default_rng(seed)
    target = LOOP_FIELD + np.array(offset)
    sp, tried = plan(target, rng)
    if sp is None:
        if not quiet:
            print(f"target {target}: no valid completion found in {tried} samples")
        return None, tried
    out = verify(sp, target)
    if not quiet:
        print("target field:", target)
        print(f"found after {tried} sampled candidates")
        for k, v in out.items():
            print(f"  {k}: {v}")
    return out, tried


if __name__ == "__main__":
    main()


def batch(n_targets=12, max_tries=25, seed=1):
    """Success rate over random segment-field targets in a box around what a
    short segment continuing the loop naturally produces."""
    rng = np.random.default_rng(seed)
    found, tries, worst = 0, [], 0.0
    for _ in range(n_targets):
        offset = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.5, -0.15), rng.uniform(-0.2, 0.2)])
        target = LOOP_FIELD + offset
        sp, tried = plan(target, rng, max_tries=max_tries)
        if sp is None:
            continue
        found += 1
        tries.append(tried)
        worst = max(worst, verify(sp, target)["total_error_extrap"])
    return found, n_targets, tries, worst
