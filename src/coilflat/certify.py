"""Certified geometry checks (Phase 4, Q4).

Sampled checks can miss a violation between samples.  Here every limit is
checked by a bound that holds on a whole parameter interval:

* A wire is a list of cubic "spans".  On a sub-interval of a span the cubic
  and its derivatives are enclosed by their Bernstein coefficients (convex
  hull property), and the wire's distance from A, speed and curvature are
  enclosed by interval arithmetic on the formulas.  Where the enclosure does
  not decide, the sub-interval is halved; a point value over the limit is a
  definite violation.
* Clearance uses sub-arcs with a rigorous upper bound on their length: every
  point of a sub-arc lies within half that length of its midpoint, so two
  sub-arcs are at least |m_i - m_j| - (L_i + L_j)/2 apart.

The bounds are rigorous in exact arithmetic.  Floating-point rounding is not
controlled; decisions are taken with a relative margin of 1e-9.

Two kinds of span:
  tau-gauge  P(tau) = (q, p) cubic in tau; the wire is theory.md (3.7)
  world      the wire itself is a cubic in the span parameter (B-spline spans)
"""
import numpy as np

from .core import wire_speed_curvature
from .planner import wire_from_P

EPS = 1e-9


# ------------------------------------------------------------ interval arithmetic on arrays

def iadd(a, b):
    return a[0] + b[0], a[1] + b[1]


def isub(a, b):
    return a[0] - b[1], a[1] - b[0]


def imul(a, b):
    p = np.stack([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    return p.min(axis=0), p.max(axis=0)


def isq(a):
    lo = np.where((a[0] <= 0) & (a[1] >= 0), 0.0, np.minimum(a[0] ** 2, a[1] ** 2))
    return lo, np.maximum(a[0] ** 2, a[1] ** 2)


def iscale(a, c):
    """Multiply by a real array or scalar of either sign."""
    lo, hi = a[0] * c, a[1] * c
    return np.minimum(lo, hi), np.maximum(lo, hi)


def iinv_pos(a):
    """1 / a for a > 0."""
    return 1.0 / a[1], 1.0 / a[0]


def ipow_pos(a, e):
    """a ** e for a > 0 and any real e."""
    lo, hi = a[0] ** e, a[1] ** e
    return np.minimum(lo, hi), np.maximum(lo, hi)


# ------------------------------------------------------------ cubic enclosures

def cubic_enclosures(f0, f1, m0, m1, a, b):
    """Enclosures on u in [a, b] (arrays, within [0, 1]) of the cubic with
    f(0) = f0, f(1) = f1, f'(0) = m0, f'(1) = m1, and of df/du and d2f/du2."""
    c1, c2, c3 = m0, -3 * f0 + 3 * f1 - 2 * m0 - m1, 2 * f0 - 2 * f1 + m0 + m1
    w = b - a
    fa = ((c3 * a + c2) * a + c1) * a + f0
    d1 = ((3 * c3 * a + 2 * c2) * a + c1) * w
    d2 = (3 * c3 * a + c2) * w * w
    d3 = c3 * w ** 3
    B = np.stack([fa, fa + d1 / 3, fa + 2 * d1 / 3 + d2 / 3, fa + d1 + d2 + d3])
    e0 = (3 * c3 * a + 2 * c2) * a + c1                  # df/du at a
    e1 = (6 * c3 * a + 2 * c2) * w
    e2 = 3 * c3 * w * w
    D = np.stack([e0, e0 + e1 / 2, e0 + e1 + e2])
    s0, s1 = 6 * c3 * a + 2 * c2, 6 * c3 * b + 2 * c2
    return (B.min(0), B.max(0)), (D.min(0), D.max(0)), (np.minimum(s0, s1), np.maximum(s0, s1))


def _kappa_bound(d1, d2):
    """Upper bound of |r' x r''| / |r'|^3 and bounds of the speed from enclosures of r' and r'' (lists of 3)."""
    cx = isub(imul(d1[1], d2[2]), imul(d1[2], d2[1]))
    cy = isub(imul(d1[2], d2[0]), imul(d1[0], d2[2]))
    cz = isub(imul(d1[0], d2[1]), imul(d1[1], d2[0]))
    cross_hi = np.sqrt(isq(cx)[1] + isq(cy)[1] + isq(cz)[1])
    s = [isq(v) for v in d1]
    sp_lo = np.sqrt(s[0][0] + s[1][0] + s[2][0])
    sp_hi = np.sqrt(s[0][1] + s[1][1] + s[2][1])
    with np.errstate(divide="ignore", invalid="ignore"):
        kap = np.where(sp_lo > 0, cross_hi / sp_lo ** 3, np.inf)
    return kap, sp_lo, sp_hi


# ------------------------------------------------------------ span kinds

class TauSpans:
    """The knot intervals of a TauBranch (chart coordinates; distance and curvature do not depend on the chart)."""

    def __init__(self, br, chart=None):
        self.br, self.chart = br, chart
        self.n = len(br.taus) - 1
        self.t0 = br.taus[:-1]
        self.h = np.diff(br.taus)
        self.f0, self.f1 = br.P[:-1], br.P[1:]
        self.m0, self.m1 = br.dP[:-1] * self.h[:, None], br.dP[1:] * self.h[:, None]

    def bounds(self, seg, a, b):
        """(R_lo, R_hi, kappa_hi, speed_lo, speed_hi) on sub-intervals; speed is per unit of the span parameter u."""
        h = self.h[seg]
        ta, tb = self.t0[seg] + h * a, self.t0[seg] + h * b
        tau = (np.minimum(ta, tb), np.maximum(ta, tb))
        P, P1, P2 = [], [], []
        for k in range(2):
            e0, e1, e2 = cubic_enclosures(self.f0[seg, k], self.f1[seg, k], self.m0[seg, k], self.m1[seg, k], a, b)
            P.append(e0)
            P1.append(iscale(e1, 1.0 / h))
            P2.append(iscale(e2, 1.0 / (h * h)))
        q, p = P
        g = iadd((np.ones_like(a), np.ones_like(a)), iadd(isq(q), isq(p)))
        g1 = iscale(iadd(imul(q, P1[0]), imul(p, P1[1])), 2.0)
        g2 = iscale(iadd(iadd(isq(P1[0]), imul(q, P2[0])), iadd(isq(P1[1]), imul(p, P2[1]))), 2.0)
        invg, invt = iinv_pos(g), iinv_pos(tau)
        z = imul(invt, ipow_pos(g, -1.5))
        A = iadd(invt, iscale(imul(g1, invg), 1.5))
        z1 = iscale(imul(z, A), -1.0)
        A1 = iadd(iscale(isq(invt), -1.0), iscale(isub(imul(g2, invg), imul(isq(g1), isq(invg))), 1.5))
        z2 = isub(iscale(imul(z1, A), -1.0), imul(z, A1))
        d1 = [iadd(imul(P1[0], z), imul(q, z1)), iadd(imul(P1[1], z), imul(p, z1)), z1]
        d2 = [iadd(iadd(imul(P2[0], z), iscale(imul(P1[0], z1), 2.0)), imul(q, z2)),
              iadd(iadd(imul(P2[1], z), iscale(imul(P1[1], z1), 2.0)), imul(p, z2)), z2]
        kap, sp_lo, sp_hi = _kappa_bound(d1, d2)
        R = imul(invt, invg)
        return R[0], R[1], kap, sp_lo * np.abs(h), sp_hi * np.abs(h)

    def point(self, seg, u):
        """(R, kappa, world position) at points."""
        tau = self.t0[seg] + self.h[seg] * u
        rd = self.br.wire(tau, order=2)
        x = rd[:, :, 0]
        return np.linalg.norm(x, axis=1), wire_speed_curvature(rd)[1], (self.chart.to_world(x) if self.chart is not None else x)


class WorldSpans:
    """Spans of a curve that is itself a cubic in each span: end points X0, X1 (n, 3) and end derivatives
    M0, M1 with respect to the span parameter u in [0, 1]."""

    def __init__(self, X0, X1, M0, M1):
        self.f0, self.f1, self.m0, self.m1 = (np.asarray(v, float) for v in (X0, X1, M0, M1))
        self.n = len(self.f0)

    def bounds(self, seg, a, b):
        X, d1, d2 = [], [], []
        for k in range(3):
            e0, e1, e2 = cubic_enclosures(self.f0[seg, k], self.f1[seg, k], self.m0[seg, k], self.m1[seg, k], a, b)
            X.append(e0); d1.append(e1); d2.append(e2)
        s = [isq(v) for v in X]
        R_lo, R_hi = np.sqrt(s[0][0] + s[1][0] + s[2][0]), np.sqrt(s[0][1] + s[1][1] + s[2][1])
        kap, sp_lo, sp_hi = _kappa_bound(d1, d2)
        return R_lo, R_hi, kap, sp_lo, sp_hi

    def point(self, seg, u):
        f0, f1, m0, m1 = self.f0[seg], self.f1[seg], self.m0[seg], self.m1[seg]
        u = u[:, None]
        c2, c3 = -3 * f0 + 3 * f1 - 2 * m0 - m1, 2 * f0 - 2 * f1 + m0 + m1
        x = ((c3 * u + c2) * u + m0) * u + f0
        v = (3 * c3 * u + 2 * c2) * u + m0
        acc = 6 * c3 * u + 2 * c2
        sp = np.linalg.norm(v, axis=1)
        kap = np.linalg.norm(np.cross(v, acc), axis=1) / sp ** 3
        return np.linalg.norm(x, axis=1), kap, x

    @classmethod
    def from_bspline(cls, knots, ctrl, k=3):
        from scipy.interpolate import BSpline
        sp = BSpline(knots, ctrl, k)
        ub = np.unique(knots)
        d = sp.derivative()
        a, b = ub[:-1], ub[1:]
        eps = 1e-12
        X0, X1 = sp(a), sp(b)
        M0, M1 = d(a + eps * (b - a)) * (b - a)[:, None], d(b - eps * (b - a)) * (b - a)[:, None]
        return cls(X0, X1, M0, M1)


# ------------------------------------------------------------ limits

def certify_limits(spans, R_min, R_max, kappa_max, start=8, max_depth=16):
    """Certified check of distance and curvature over all spans.

    Returns dict(status = "pass" | "fail" | "undecided", kappa_bound, R_lo, R_hi, boxes, depth, why).
    "pass": every point of the wire is within the limits.  "fail": a point over a limit was found.
    "undecided": the enclosure could not decide somewhere at the finest subdivision."""
    seg = np.repeat(np.arange(spans.n), start)
    a = np.tile(np.arange(start) / start, spans.n)
    b = a + 1.0 / start
    out = dict(status="pass", kappa_bound=0.0, R_lo=np.inf, R_hi=0.0, boxes=0, depth=0, why="")
    for depth in range(max_depth + 1):
        with np.errstate(all="ignore"):
            R_lo, R_hi, kap, _, _ = spans.bounds(seg, a, b)
        out["boxes"] += len(seg)
        good = (R_lo >= R_min * (1 - EPS)) & (R_hi <= R_max * (1 + EPS)) & (kap <= kappa_max * (1 + EPS)) & np.isfinite(kap)
        if good.any():
            out["kappa_bound"] = max(out["kappa_bound"], float(kap[good].max()))
            out["R_lo"] = min(out["R_lo"], float(R_lo[good].min()))
            out["R_hi"] = max(out["R_hi"], float(R_hi[good].max()))
        if good.all():
            out["depth"] = depth
            return out
        seg, a, b = seg[~good], a[~good], b[~good]
        mid = 0.5 * (a + b)
        with np.errstate(all="ignore"):
            Rm, km, _ = spans.point(seg, mid)
        bad = (Rm < R_min * (1 - EPS)) | (Rm > R_max * (1 + EPS)) | (km > kappa_max * (1 + EPS)) | ~np.isfinite(km)
        if bad.any():
            i = int(np.argmax(bad))
            out.update(status="fail", depth=depth,
                       why="distance" if (Rm[i] < R_min or Rm[i] > R_max) else "bend",
                       value=float(km[i]) if not (Rm[i] < R_min or Rm[i] > R_max) else float(Rm[i]))
            return out
        if depth == max_depth:
            break
        seg = np.concatenate([seg, seg])
        a, b = np.concatenate([a, mid]), np.concatenate([mid, b])
    out.update(status="undecided", depth=max_depth, why="enclosure")
    return out


# ------------------------------------------------------------ sub-arcs and clearance

def subarcs(span_list, per_span=40):
    """Sub-arcs of a wire made of several span objects in order of travel: midpoints (N, 3) in world
    coordinates and rigorous upper and lower bounds on their lengths (N,)."""
    mids, Lhi, Llo = [], [], []
    for sp in span_list:
        seg = np.repeat(np.arange(sp.n), per_span)
        a = np.tile(np.arange(per_span) / per_span, sp.n)
        b = a + 1.0 / per_span
        with np.errstate(all="ignore"):
            _, _, _, sp_lo, sp_hi = sp.bounds(seg, a, b)
            _, _, x = sp.point(seg, 0.5 * (a + b))
        mids.append(x)
        Lhi.append(sp_hi / per_span)
        Llo.append(sp_lo / per_span)
    return np.vstack(mids), np.concatenate(Lhi), np.concatenate(Llo)


def loop_distance(x, loop_radius=2.0):
    return np.sqrt((np.hypot(x[:, 0], x[:, 2]) - loop_radius) ** 2 + x[:, 1] ** 2)


def certify_clearance(mids, Lhi, Llo, tail=None, tail_step=None, D=0.10, skip=0.30, loop_radius=2.0):
    """Certified clearance of a wire given as sub-arcs, against itself, the loop, and a tail (the lead)
    given as points `tail` (M, 3) on it, spaced at most `tail_step` apart.

    The requirement: any two points of the wire more than `skip` apart along it are at least D apart;
    points more than `skip` from the start are at least D from the loop; points more than `skip` from the
    end are at least D from the tail; the tail is at least D from the loop.

    "pass": certified for every point (sub-arcs are exempt only if certainly within `skip`, by upper
    bounds on arc length).  "fail": a definite violation, shown by actual points (midpoints of sub-arcs
    whose arc positions are certainly beyond `skip`, by lower bounds).  Otherwise "undecided"."""
    if not (np.all(np.isfinite(Lhi)) and np.all(np.isfinite(Llo))):
        return dict(status="undecided", why="length bound")
    half = 0.5 * Lhi
    cum = np.concatenate([[0.0], np.cumsum(Lhi)])            # upper bounds on arc length to sub-arc boundaries
    cumlo = np.concatenate([[0.0], np.cumsum(Llo)])          # lower bounds
    mid_lo = cumlo[:-1] + 0.5 * Llo                          # lower bound on the arc position of each midpoint
    N = len(mids)
    undecided = []
    dl = loop_distance(mids, loop_radius)
    if np.any((mid_lo > skip) & (dl < D * (1 - EPS))):
        return dict(status="fail", why="wire-loop")
    if np.any((cum[1:] > skip) & (dl - half < D)):
        undecided.append("wire-loop")
    d = np.linalg.norm(mids[:, None, :] - mids[None, :, :], axis=2)
    i, j = np.triu_indices(N, 1)
    sep_lo = mid_lo[j] - (cumlo[i] + 0.5 * Llo[i]) - 0.0     # lower bound on the separation of the two midpoints
    sep_lo = (cumlo[j] - cumlo[i + 1]) + 0.5 * (Llo[i] + Llo[j])
    if np.any((sep_lo > skip) & (d[i, j] < D * (1 - EPS))):
        return dict(status="fail", why="wire-wire")
    if np.any((cum[j + 1] - cum[i] > skip) & (d[i, j] - half[i] - half[j] < D)):
        undecided.append("wire-wire")
    if tail is not None:
        tl = loop_distance(tail, loop_radius)
        if np.any(tl < D * (1 - EPS)):
            return dict(status="fail", why="lead-loop")
        if np.any(tl < D + 0.5 * tail_step):
            undecided.append("lead-loop")
        dt = np.linalg.norm(mids[:, None, :] - tail[None, :, :], axis=2).min(axis=1)
        end_lo = (cumlo[-1] - cumlo[1:]) + 0.5 * Llo          # lower bound on each midpoint's distance along the wire to its end
        if np.any((end_lo > skip) & (dt < D * (1 - EPS))):
            return dict(status="fail", why="lead-wire")
        if np.any((cum[-1] - cum[:-1] > skip) & (dt - half - 0.5 * tail_step < D)):
            undecided.append("lead-wire")
    if undecided:
        return dict(status="undecided", why=",".join(undecided))
    return dict(status="pass", why="")


def certify_clearance_refined(span_list, tail_fn=None, per_span=(20, 40, 80, 160, 320), max_arcs=2400, **kw):
    """certify_clearance with finer sub-arcs until it decides."""
    out = None
    for n in per_span:
        mids, Lhi, Llo = subarcs(span_list, n)
        if len(mids) > max_arcs and out is not None:
            break
        tail, step = tail_fn() if tail_fn is not None else (None, None)
        out = certify_clearance(mids, Lhi, Llo, tail, step, **kw)
        out["subarcs"] = len(mids)
        if out["status"] != "undecided":
            return out
    return out


def certify_obstacles(span_list, distance, D=0.10, tail=None, tail_step=None, per_span=(20, 40, 80, 160, 320), max_arcs=6000):
    """Certified clearance D of a wire from fixed obstacles given by `distance`, a function of
    points (N, 3) that never exceeds the true distance to the obstacles and is zero inside them.
    A sub-arc with midpoint m and length at most L lies within L / 2 of m, so distance(m) - L / 2 >= D
    certifies it.  `tail` (points at most tail_step apart, e.g. the lead) is certified the same way.
    Returns dict(status = "pass" | "fail" | "undecided", why, margin): "fail" when a midpoint or a
    tail point is inside an obstacle."""
    out = dict(status="pass", why="", margin=np.inf)
    if tail is not None:
        dt = distance(tail)
        if np.any(dt <= 0.0):
            return dict(status="fail", why="lead-obstacle", margin=0.0)
        out["margin"] = float((dt - 0.5 * tail_step).min())
        if out["margin"] < D:
            return dict(status="undecided", why="lead-obstacle", margin=out["margin"])
    res = None
    for n in per_span:
        mids, Lhi, _ = subarcs(span_list, n)
        if len(mids) > max_arcs and res is not None:
            break
        if not np.all(np.isfinite(Lhi)):
            return dict(status="undecided", why="length bound", margin=-np.inf)
        d = distance(mids)
        if np.any(d <= 0.0):
            return dict(status="fail", why="wire-obstacle", margin=0.0)
        m = float((d - 0.5 * Lhi).min())
        res = dict(status="pass" if m >= D else "undecided", why="" if m >= D else "wire-obstacle", margin=min(m, out["margin"]),
                   subarcs=len(mids))
        if res["status"] == "pass":
            return res
    return res


# ------------------------------------------------------------ the lead

def radial_lead(end, lead_to=6.0, step=0.005):
    """The lead as modelled until Q4: straight from the wire's end along the radial direction (a kink at the end)."""
    Re = np.linalg.norm(end)
    s = np.arange(Re, max(lead_to, Re + 1.0) + step, step)     # at least one unit of lead, whatever the end's distance
    return s[:, None] * (end / Re)[None, :], step


def fillet_lead(end, tangent, rho, lead_to=6.0, step=0.005):
    """A lead with a valid bend.  From the wire's end (position `end`, unit `tangent`) a circular arc of
    radius rho in the plane through A containing `end` and `tangent`, turning until its tangent is radial
    and outward, then straight along the radius to distance lead_to.  The straight part is radial, so it
    adds no field at A; the arc does.

    Returns dict(points (M, 3) at spacing <= step, step, arc_points, angle, field of the arc at A for
    K = 1 (as a function of nothing else), end of arc) or None if tangent and position are parallel
    (then the radial lead is already smooth: angle 0 or pi)."""
    end, t = np.asarray(end, float), np.asarray(tangent, float)
    t = t / np.linalg.norm(t)
    e = end / np.linalg.norm(end)
    nrm = np.cross(e, t)
    s = np.linalg.norm(nrm)
    if s < 1e-9:
        if e @ t > 0:
            pts, st = radial_lead(end, lead_to, step)
            return dict(points=pts, step=st, arc_points=end[None, :], angle=0.0, field=np.zeros(3), arc_end=end, rho=rho)
        nrm = np.cross(e, [1.0, 0.0, 0.0])
        if np.linalg.norm(nrm) < 1e-6:
            nrm = np.cross(e, [0.0, 1.0, 0.0])
        s = np.linalg.norm(nrm)
    nrm = nrm / s
    best = None
    for sign in (1.0, -1.0):                                 # turn either way in the plane
        side = sign * np.cross(nrm, t)                       # unit vector from the wire's end towards the arc's centre
        c = end + rho * side
        phi = np.linspace(0.0, 2 * np.pi, 7201)
        pos = c[None, :] - rho * np.cos(phi)[:, None] * side[None, :] + rho * np.sin(phi)[:, None] * t[None, :]
        tan = np.sin(phi)[:, None] * side[None, :] + np.cos(phi)[:, None] * t[None, :]
        crs = np.einsum("ij,j->i", np.cross(pos, tan), nrm)
        out = np.einsum("ij,ij->i", pos, tan)
        idx = np.where((crs[:-1] * crs[1:] <= 0) & (out[:-1] > 0))[0]
        if len(idx) == 0:
            continue
        k = idx[0]

        def g(a, side=side, c=c):                             # n . (position x tangent) at arc angle a
            po = c - rho * np.cos(a) * side + rho * np.sin(a) * t
            ta = np.sin(a) * side + np.cos(a) * t
            return float(np.cross(po, ta) @ nrm)

        lo, hi = phi[k], phi[k + 1]                          # bisection: the angle must be a smooth function of the end state
        glo = g(lo)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (g(mid) <= 0) == (glo <= 0):
                lo = mid
            else:
                hi = mid
        ang = 0.5 * (lo + hi)
        if best is None or ang < best[0]:
            best = (ang, side, c)
    if best is None:
        return None
    ang, side, c = best
    n_arc = max(8, int(np.ceil(rho * ang / step)) + 1)
    ph = np.linspace(0.0, ang, n_arc)
    arc = c[None, :] - rho * np.cos(ph)[:, None] * side[None, :] + rho * np.sin(ph)[:, None] * t[None, :]
    # field of the arc by Biot-Savart on a fine polyline, Richardson-extrapolated
    from .core import segment_field
    fl = []
    for m in (400, 800):
        pp = np.linspace(0.0, ang, m + 1)
        a = c[None, :] - rho * np.cos(pp)[:, None] * side[None, :] + rho * np.sin(pp)[:, None] * t[None, :]
        fl.append(segment_field(a[:-1], a[1:], K=1.0).sum(axis=0))
    field = (4 * fl[1] - fl[0]) / 3
    a_end = arc[-1]
    Re = np.linalg.norm(a_end)
    srad = np.arange(Re, max(lead_to, Re + 1.0) + step, step)
    pts = np.vstack([arc, srad[1:, None] * (a_end / Re)[None, :]])
    return dict(points=pts, step=max(step, rho * ang / (n_arc - 1)), arc_points=arc, angle=float(ang), field=field,
                arc_end=a_end, rho=rho)
