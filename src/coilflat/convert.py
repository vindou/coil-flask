"""World-space curve to chained tau-gauge pieces (Phase 4, Q6).

Given a smooth wire as a dense polyline in world coordinates, cut it into
stretches each of which one chart can hold (z > 0, |P| bounded, tau monotone)
and fit a C^1 piecewise-cubic P(tau) to each.  At every cut the chart is the
one, among candidates, that holds the longest stretch of the remaining curve.
The result follows the curve only approximately and its junctions are not
exactly continuous; multiple shooting (multishoot.Problem) restores
continuity and the field.
"""
import numpy as np

from .charts import Chart
from .planner import TauBranch


def _stretch(chart, pts, rho_max, min_rel_step=1e-4, slow=0.25):
    """How many leading points of `pts` the chart holds with z > 0, |P| <= rho_max and tau strictly
    monotone.  Returns (count, tau array, P array, evenness)."""
    xc = chart.to_chart(pts)
    R = np.linalg.norm(xc, axis=1)
    z = xc[:, 2]
    ok = z > R / np.sqrt(1.0 + rho_max ** 2)
    if not ok[0]:
        return 0, None, None, 0.0
    n = len(pts) if ok.all() else int(np.argmin(ok))
    if n < 3:
        return 0, None, None, 0.0
    tau = z[:n] ** 2 / R[:n] ** 3
    d = np.diff(tau)
    sgn = np.sign(d[0])
    if sgn == 0:
        return 0, None, None, 0.0
    # tau must keep advancing at a healthy rate: where a chart's tau is about to turn back along the curve
    # dP/dtau blows up and the chart cannot represent the wire (Phase 2 lesson; an earlier version only
    # required tau to be monotone and produced pieces with |P| of 1e12).
    a = sgn * d
    mono = a > min_rel_step * tau[:-1] / len(pts)
    m = n if mono.all() else int(np.argmin(mono)) + 1
    for _ in range(30):                                  # shrink until every step is at least `slow` of the median step
        if m < 6:
            return 0, None, None, 0.0
        low = a[: m - 1] < slow * np.median(a[: m - 1])
        if not low.any():
            break
        k = int(np.argmax(low))
        if k < 5:
            return 0, None, None, 0.0                    # tau is nearly stationary at the start: wrong chart for this point
        m = k + 1
    if m < 3:
        return 0, None, None, 0.0
    dd = np.abs(d[: m - 1])
    even = float(np.median(dd) / dd.max()) if dd.max() > 0 else 0.0
    return m, tau[:m], xc[:m, :2] / z[:m, None], even


def _candidates(pts, i, rng, n_random=24):
    """Chart axes to try at point i: directions of the curve's own points ahead, and random ones on the same side."""
    x = pts[i]
    ahead = [min(len(pts) - 1, i + k) for k in (0, len(pts) // 40, len(pts) // 20, len(pts) // 10, len(pts) // 5)]
    axes = [pts[j] / np.linalg.norm(pts[j]) for j in ahead]
    e = x / np.linalg.norm(x)
    for _ in range(n_random):
        v = e + 0.9 * rng.normal(size=3)
        v /= np.linalg.norm(v)
        if v @ x > 0:
            axes.append(v)
    return axes


def curve_to_pieces(pts, edges_per_piece=24, rho_max=2.0, min_points=12, max_pieces=12, rng=None, first_tangent=None):
    """Cut the polyline `pts` (N, 3), dense and in order of travel, into tau-gauge pieces.

    Returns [(Chart, TauBranch), ...] or None if some stretch cannot be held by any candidate chart.
    The first knot of the first piece is the exact tau-gauge state of (pts[0], first_tangent) if given."""
    rng = rng or np.random.default_rng(0)
    pts = np.asarray(pts, float)
    out, i = [], 0
    while i < len(pts) - 1:
        if len(out) >= max_pieces:
            return None
        best = None
        for axis in _candidates(pts, i, rng):
            ch = Chart(axis)
            m, tau, P, even = _stretch(ch, pts[i:], rho_max)
            if m >= min(min_points, len(pts) - i) and (best is None or (m, even) > (best[0], best[4])):
                best = (m, ch, tau, P, even)
        if best is None:
            return None
        m, ch, tau, P, _ = best
        if i + m < len(pts) and m > 2 * min_points:
            m = m - min_points // 2                      # stop a little short of the chart's edge
            tau, P = tau[:m], P[:m]
        # Fit in the planner's own form: constant P'' on each edge, knots spread evenly along the curve.
        # Each edge's P'' is the mean of the curve's own d2P/dtau2 over the edge, and the piece is integrated
        # from the curve's state at its start.  This reproduces the curve's bending; position drifts a little
        # along the piece and multiple shooting takes that out.  Two earlier fits are recorded in PROGRESS.md
        # Q6: interpolating knot values and slopes (pieces 0.4 to 2 off the curve) and least squares on
        # positions (within 0.03 of the curve but with curvature 17 to 56 where the curve has 3 to 8).
        n_e = int(min(edges_per_piece, max(2, (m - 1) // 4)))
        idx = np.unique(np.round(np.linspace(0, m - 1, n_e + 1)).astype(int))
        knots = tau[idx]
        n_e = len(knots) - 1
        d1 = np.stack([np.gradient(P[:, c], tau) for c in range(2)], axis=1)
        d2 = np.stack([np.gradient(d1[:, c], tau) for c in range(2)], axis=1)
        P0, dP0 = P[0].copy(), d1[0].copy()
        if not out and first_tangent is not None:
            _, P0, dP0, _, _ = ch.root(pts[0], first_tangent)
            P0, dP0 = np.asarray(P0, float), np.asarray(dP0, float)
        Pk, dPk = [P0], [dP0]
        for k in range(n_e):
            h = knots[k + 1] - knots[k]
            # mean of P'' over the edge = change of slope over the edge / h, taken from the curve's own slopes
            acc = (d1[idx[k + 1]] - d1[idx[k]]) / h if k > 0 or first_tangent is None or out else (d1[idx[1]] - dP0) / h
            Pk.append(Pk[-1] + dPk[-1] * h + 0.5 * acc * h * h)
            dPk.append(dPk[-1] + acc * h)
        Pk, dPk = np.array(Pk), np.array(dPk)
        del d2
        out.append((ch, TauBranch(knots, Pk, dPk)))
        i += m - 1
    return out
