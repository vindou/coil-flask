"""Junctions between tau-gauge branches in different charts (Phase 3, P0).

At the end of a branch the wire has a world position x and unit tangent t.
A continuation in another chart starts from the root that chart assigns to
(x, t).  Position and tangent are continuous by construction; curvature may
jump unless the first control is matched.

Choosing the chart.  Validity (x on the chart's side) is not enough: Phase 2
found a valid chart that gave curvature 515 where a good one gave 0.85.  What
matters is how evenly the chart's tau advances along the wire that follows.
That wire is not known yet, so the score probes a fan of possible
continuations (straight on, and bending either way in two directions) and
asks that tau keep advancing evenly along all of them.
"""
import numpy as np

from .charts import Chart
from .planner import TauBranch, Limits
from .core import wire_speed_curvature


def _fan(x, t, length, kappa, n_s=9):
    """Probe curves leaving x along t: straight, and four circular arcs."""
    a = np.cross(t, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 0.3:
        a = np.cross(t, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(t, a)
    s = np.linspace(0.0, length, n_s)
    X, T = [x[None, :] + s[:, None] * t[None, :]], [np.repeat(t[None, :], n_s, axis=0)]
    for n in (a, -a, b, -b):
        X.append(x[None, :] + (np.sin(kappa * s) / kappa)[:, None] * t[None, :]
                 + ((1 - np.cos(kappa * s)) / kappa)[:, None] * n[None, :])
        T.append(np.cos(kappa * s)[:, None] * t[None, :] + np.sin(kappa * s)[:, None] * n[None, :])
    return np.stack(X), np.stack(T)            # (5, n_s, 3)


def tau_rate(chart, X, T):
    """d tau / d s of `chart` along world points X with unit tangents T; also cos(polar angle)."""
    xc, tc = X @ chart.M.T, T @ chart.M.T
    R = np.linalg.norm(xc, axis=-1)
    z = xc[..., 2]
    rate = 2 * z * tc[..., 2] / R ** 3 - 3 * z * z * np.sum(xc * tc, axis=-1) / R ** 5
    return rate, z / R


def chart_score(chart, x, t, fan=None, min_cos=0.3):
    """Evenness of tau over the probe fan, in [0, 1]; -1 if the junction point
    itself is unusable in this chart."""
    R = np.linalg.norm(x)
    if fan is None:
        fan = _fan(x, t, 0.4 * R, 1.5 / R)
    rate, cz = tau_rate(chart, *fan)
    if cz[0, 0] < min_cos:
        return -1.0
    sgn = np.sign(rate[0, 0])
    if sgn == 0:
        return -1.0
    per = []
    for k in range(rate.shape[0]):
        ok = np.all(cz[k] > 0.15) and np.all(rate[k] * sgn > 0)
        per.append(np.abs(rate[k]).min() / np.abs(rate[k]).max() if ok else 0.0)
    return float(np.mean(per))


def choose_chart(x, t, rng, n_candidates=48, avoid_axis=None, avoid_cos=0.9, min_score=0.05):
    """Best of `n_candidates` random charts for a continuation from (x, t).

    avoid_axis: do not return a chart whose axis is within arccos(avoid_cos)
    of this one (use it to force a change of chart).
    Returns (chart, score, root) or (None, score, None); root is
    (tau0, P0, dP0, direction, |dtau/ds|)."""
    R = np.linalg.norm(x)
    fan = _fan(x, t, 0.4 * R, 1.5 / R)
    best, best_score = None, -1.0
    for _ in range(n_candidates):
        e = rng.normal(size=3)
        e /= np.linalg.norm(e)
        if e @ x < 0:
            e = -e
        if avoid_axis is not None and e @ avoid_axis > avoid_cos:
            continue
        ch = Chart(e)
        sc = chart_score(ch, x, t, fan)
        if sc > best_score:
            best, best_score = ch, sc
    if best is None or best_score < min_score:
        return None, best_score, None
    return best, best_score, best.root(x, t)


def random_valid_chart(x, t, rng, min_cos=0.3, avoid_axis=None, avoid_cos=0.9):
    """A chart that is merely valid at (x, t): the comparison case."""
    for _ in range(200):
        e = rng.normal(size=3)
        e /= np.linalg.norm(e)
        if e @ x < 0:
            e = -e
        if e @ x < min_cos * np.linalg.norm(x):
            continue
        if avoid_axis is not None and e @ avoid_axis > avoid_cos:
            continue
        ch = Chart(e)
        root = ch.root(x, t)
        if root[4] > 0:
            return ch, root
    return None, None


def branch_end(chart, br):
    """World position, unit tangent (direction of travel) and curvature at the end of a branch."""
    rd = br.wire(br.taus[-1:], order=2)
    sgn = np.sign(br.taus[-1] - br.taus[0])
    x = chart.to_world(rd[0, :, 0])
    t = chart.to_world(rd[0, :, 1])
    t = sgn * t / np.linalg.norm(t)
    return x, t, float(wire_speed_curvature(rd)[1][0])


def matched_control(old_chart, br, new_chart, root, rel_step=2e-3):
    """P'' in the new chart that continues the old branch's curvature, from a
    quadratic through three wire points at the end of the old branch."""
    span = br.taus[-1] - br.taus[-2]
    ts = br.taus[-1] - np.array([2.0, 1.0, 0.0]) * rel_step * span
    xw = old_chart.to_world(br.wire(ts, order=0)[:, :, 0])
    xc = new_chart.to_chart(xw)
    R = np.linalg.norm(xc, axis=1)
    tau = xc[:, 2] ** 2 / R ** 3
    P = xc[:, :2] / xc[:, 2:3]
    out = np.zeros(2)
    for c in range(2):
        out[c] = 2 * np.polyfit(tau - tau[-1], P[:, c], 2)[0]
    return out


def edge_from_root(root, acc, dtau):
    """One propagation step from a root with constant P'' = acc over a signed step dtau."""
    tau0, P0, dP0 = root[0], np.asarray(root[1]), np.asarray(root[2])
    return TauBranch([tau0, tau0 + dtau], [P0, P0 + dP0 * dtau + 0.5 * acc * dtau * dtau], [dP0, dP0 + acc * dtau])


def sample_step(root_tau, direction, rng):
    """Step and control scales relative to the chart's own tau (P'' has units 1/tau^2)."""
    dt = direction * root_tau * rng.uniform(0.08, 0.4)
    mag = np.exp(rng.uniform(np.log(1.0), np.log(60.0))) * (0.3 / root_tau) ** 2
    ang = rng.uniform(0, 2 * np.pi)
    return dt, mag * np.array([np.cos(ang), np.sin(ang)])
