"""M7: self-intersection and clearance.

Problem set: the M6 task (loop + tau-gauge segment + radial lead) for a batch
of field targets, with a wire clearance D between non-adjacent wire.

Structural fact used (proved in PROGRESS.md, checked here):
  tau = z^2 / R^3 has |grad tau| <= 2 / (sqrt(3) R^2).  So two points closer
  than D, both at distance >= R0 from A, differ in tau by at most
  G D with G = 2 / (sqrt(3) (R0 - D/2)^2).
Consequences: a tau-monotone piece never meets itself, and clearance between
tau-gauge wire only needs checking inside a tau window of width G D.

Acceptance tests compared on the same stream of candidates:
  full      all-pairs clearance of the finished wire (the lazy method's check)
  window    same, but segment-segment pairs restricted to the tau window
  rule      pointwise conditions only, no pair tests: closed-form distance to
            the loop, a winding-rate limit for segment-segment clearance, and
            closed-form distance to the lead
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coilflat as cf  # noqa: E402
import m6_gluing as m6  # noqa: E402

D = 0.10                 # required clearance
SKIP = 3.0 * D           # arc length around a shared point that is exempt
GC = 2.0 / np.sqrt(3.0)  # |grad tau| <= GC / R^2


def lipschitz_check(n=200000, seed=0, r0=0.5, r1=3.0, d=D):
    """Random point pairs closer than d in the shell: max |dtau| / (G |dx|)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    x *= (rng.uniform(r0, r1, size=n) / np.linalg.norm(x, axis=1))[:, None]
    step = rng.normal(size=(n, 3))
    step *= (rng.uniform(0, d, size=n) / np.linalg.norm(step, axis=1))[:, None]
    y = x + step
    keep = np.linalg.norm(y, axis=1) >= r0
    x, y = x[keep], y[keep]
    tau = lambda p: p[:, 2] ** 2 / np.linalg.norm(p, axis=1) ** 3  # noqa: E731
    G = GC / (r0 - d / 2) ** 2
    return float(np.max(np.abs(tau(x) - tau(y)) / (G * np.linalg.norm(x - y, axis=1))))


def candidates(target, rng, max_tries=25, max_out=6):
    """All root candidates meeting the M6 limits (not only the first)."""
    seg_target = target - m6.LOOP_FIELD
    out = []
    for _ in range(max_tries):
        tau_end = m6.junction_state()[0] * rng.uniform(1.4, 3.0)
        rho_end = rng.uniform(0.1, 0.7)

        def resid(gamma):
            sp = m6.build((tau_end, rho_end, gamma), seg_target[:2])
            return np.nan if sp is None else m6.axial_field(sp) - seg_target[2]

        gammas = np.linspace(-3 * np.pi, 3 * np.pi, 49)
        vals = np.array([resid(g) for g in gammas])
        for i in np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]:
            lo, hi, flo = gammas[i], gammas[i + 1], vals[i]
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                fm = resid(mid)
                if np.sign(fm) == np.sign(flo):
                    lo, flo = mid, fm
                else:
                    hi = mid
            sp = m6.build((tau_end, rho_end, 0.5 * (lo + hi)), seg_target[:2])
            if sp is not None and abs(m6.axial_field(sp) - seg_target[2]) < 1e-8 and m6.spline_ok(sp):
                out.append(sp)
                if len(out) >= max_out:
                    return out
    return out


def geometry(sp, per_interval=30, n_loop=600, n_lead=120):
    taus = sp.sample_taus(per_interval)
    rd = sp.wire(taus, order=1)
    seg = rd[:, :, 0]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))])
    loop = m6.loop_points(n_loop)
    loop_arc = np.linspace(0.0, 2 * np.pi * m6.A_RADIUS, n_loop + 1)
    end = seg[-1]
    lead = end[None, :] * np.linspace(1.0, 6.0 / np.linalg.norm(end), n_lead)[:, None]
    return dict(taus=taus, seg=seg, arc=arc, loop=loop, loop_arc=loop_arc, lead=lead, P=sp.derivs(taus))


def min_dist(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.inf
    return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2).min()))


def loop_distance(x):
    """Exact distance from points to the loop (circle of radius A in the x-z plane)."""
    return np.sqrt((np.hypot(x[:, 0], x[:, 2]) - m6.A_RADIUS) ** 2 + x[:, 1] ** 2)


def other_pieces(g):
    """Clearance against the loop and the lead.  Returns the set of failures."""
    seg, arc, loop, la, lead = g["seg"], g["arc"], g["loop"], g["loop_arc"], g["lead"]
    bad = set()
    far_seg = seg[arc > SKIP]
    far_loop = loop[(la > SKIP) & (la < la[-1] - SKIP)]
    if min_dist(far_seg, loop) < D or min_dist(seg, far_loop) < D:
        bad.add("segment-loop")
    lead_arc = np.linalg.norm(lead - lead[0], axis=1)
    if min_dist(lead[lead_arc > SKIP], seg) < D or min_dist(lead, seg[arc < arc[-1] - SKIP]) < D:
        bad.add("lead-segment")
    if min_dist(lead, loop) < D:
        bad.add("lead-loop")
    return bad


def lead_ok(g):
    """Lead against segment and loop, using closed-form distances (O(n))."""
    seg, arc, lead = g["seg"], g["arc"], g["lead"]
    if np.any(loop_distance(lead) < D):
        return False
    e = lead[0] / np.linalg.norm(lead[0])
    R_end = np.linalg.norm(lead[0])
    body = seg[arc < arc[-1] - SKIP]
    along = body @ e
    perp = np.linalg.norm(body - along[:, None] * e[None, :], axis=1)
    dist = np.where(along >= R_end, perp, np.linalg.norm(body - lead[0], axis=1))
    return not np.any(dist < D)


def self_full(g):
    seg, arc = g["seg"], g["arc"]
    d2 = ((seg[:, None, :] - seg[None, :, :]) ** 2).sum(axis=2)
    far = np.abs(arc[:, None] - arc[None, :]) > SKIP
    return (not np.any(far & (d2 < D * D))), int(far.sum() // 2)


def self_window(g):
    """Segment-segment clearance using only pairs inside the tau window."""
    seg, arc, taus = g["seg"], g["arc"], g["taus"]
    R0 = np.linalg.norm(seg, axis=1).min()
    width = GC / (R0 - D / 2) ** 2 * D
    hi = np.searchsorted(taus, taus + width, side="right")
    pairs = 0
    for i in range(len(seg)):
        j = np.arange(i + 1, hi[i])
        j = j[arc[j] - arc[i] > SKIP]
        pairs += len(j)
        if len(j) and np.min(((seg[j] - seg[i]) ** 2).sum(axis=1)) < D * D:
            return False, pairs
    return True, pairs


def rule(g):
    """Pointwise conditions only; no pair tests anywhere.

    (a) exact closed-form distance from each segment point to the loop >= D,
        beyond SKIP from the junction (a state constraint: it depends on the
        point alone).  Near the junction the segment is exempt, as in the
        full check.
    (b) winding: per full turn of azimuth, tau advances by at least the
        window width G D, so successive turns lie in tau layers that the
        gradient bound keeps at least D apart.  Sufficient, not necessary.
    """
    seg, arc, P = g["seg"], g["arc"], g["P"]
    R = np.linalg.norm(seg, axis=1)
    if np.any(loop_distance(seg[arc > SKIP]) < D):
        return False
    q, p = P[:, 0, 0], P[:, 1, 0]
    dq, dp = P[:, 0, 1], P[:, 1, 1]
    rho2 = q * q + p * p
    with np.errstate(all="ignore"):
        dphi = np.where(rho2 > 1e-12, (q * dp - p * dq) / rho2, 0.0)   # d(azimuth)/d(tau)
    width = GC / (R.min() - D / 2) ** 2 * D
    return bool(np.all(np.abs(dphi) * width <= 2 * np.pi))


def run(n_targets=10, seed=1, max_tries=25):
    rng = np.random.default_rng(seed)
    stats = dict(cands=0, solved_any=0)
    acc = {k: 0 for k in ("full", "window", "rule")}
    tm = {k: 0.0 for k in ("full", "window", "rule", "other", "lead")}
    pairs = {"full": 0, "window": 0}
    disagree_window = 0
    rule_false_accept = 0
    solved = {k: 0 for k in ("no check", "full", "window", "rule")}
    first_idx = {k: [] for k in ("full", "window", "rule")}
    reasons = dict(self=0)
    n_seen = 0
    lead_disagree = 0
    rule_false_reject = 0
    for _ in range(n_targets):
        off = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.5, -0.15), rng.uniform(-0.2, 0.2)])
        cands = candidates(m6.LOOP_FIELD + off, np.random.default_rng(1000 * seed + n_seen), max_tries=max_tries)
        n_seen += 1
        stats["cands"] += len(cands)
        if cands:
            solved["no check"] += 1
        got = {k: None for k in ("full", "window", "rule")}
        for idx, sp in enumerate(cands):
            g = geometry(sp)
            t0 = time.perf_counter(); bad = other_pieces(g); tm["other"] += time.perf_counter() - t0
            o = not bad
            for name in bad:
                reasons[name] = reasons.get(name, 0) + 1
            t0 = time.perf_counter(); lo = lead_ok(g); tm["lead"] += time.perf_counter() - t0
            lead_disagree += (lo != (not (bad & {"lead-segment", "lead-loop"})))
            t0 = time.perf_counter(); f, nf = self_full(g); tm["full"] += time.perf_counter() - t0
            t0 = time.perf_counter(); w, nw = self_window(g); tm["window"] += time.perf_counter() - t0
            t0 = time.perf_counter(); r = rule(g); tm["rule"] += time.perf_counter() - t0
            pairs["full"] += nf
            pairs["window"] += nw
            disagree_window += (f != w)
            reasons["self"] += (not f)
            verdict = {"full": o and f, "window": o and w, "rule": lo and r}
            # the rule replaces the loop and self tests; compare with ground truth
            if verdict["rule"] and not verdict["full"]:
                rule_false_accept += 1
            if verdict["full"] and not verdict["rule"]:
                rule_false_reject += 1
            for k, v in verdict.items():
                acc[k] += v
                if v and got[k] is None:
                    got[k] = idx
        for k in got:
            if got[k] is not None:
                solved[k] += 1
                first_idx[k].append(got[k])
    return dict(n_targets=n_targets, candidates=stats["cands"], accepted=acc, solved=solved,
                seconds=tm, pairs=pairs, window_disagreements=disagree_window,
                rule_false_accepts=rule_false_accept, rule_false_rejects=rule_false_reject,
                lead_closed_form_disagreements=lead_disagree, rejected_by=reasons)


if __name__ == "__main__":
    print(f"Lipschitz bound check: max |dtau| / (G |dx|) = {lipschitz_check():.4f} (must be <= 1)")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    out = run(n_targets=n)
    for k, v in out.items():
        print(f"{k}: {v}")
