"""One acceptance test applied identically to every method (Phase 3, P3).

Input: a dense polyline sampled from the method's own smooth wire, in world
coordinates, starting at the junction on the loop.  Checked:
  distance bounds   R_min <= |x| <= R_max at every sample
  bend limit        discrete curvature (turn angle over mean adjacent segment
                    length) at every interior sample
  clearance D       wire to itself (all pairs farther apart than `skip` along
                    the wire), wire to the loop (closed-form circle distance,
                    beyond `skip` from the junction), radial lead to the wire
                    and to the loop
"""
import numpy as np


def fair_check(pts, D=0.10, skip=0.30, R_min=0.5, R_max=8.0, kappa_max=10.0, loop_radius=2.0, lead_to=6.0):
    """Returns (ok, reason).  The loop is the circle of `loop_radius` about A in the x-z plane."""
    pts = np.asarray(pts, float)
    seg = np.diff(pts, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    if np.any(ln <= 0) or not np.all(np.isfinite(pts)):
        return False, "degenerate"
    R = np.linalg.norm(pts, axis=1)
    if R.min() < R_min or R.max() > R_max:
        return False, "distance"
    d = seg / ln[:, None]
    ang = np.arccos(np.clip(np.sum(d[:-1] * d[1:], axis=1), -1, 1))
    if np.max(ang / (0.5 * (ln[:-1] + ln[1:]))) > kappa_max:
        return False, "bend"
    arc = np.concatenate([[0.0], np.cumsum(ln)])
    # wire to loop
    far = pts[arc > skip]
    if len(far):
        dl = np.sqrt((np.hypot(far[:, 0], far[:, 2]) - loop_radius) ** 2 + far[:, 1] ** 2)
        if dl.min() < D:
            return False, "wire-loop"
    # wire to itself
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
    if np.any((np.abs(arc[:, None] - arc[None, :]) > skip) & (d2 < D * D)):
        return False, "wire-wire"
    # radial lead
    end = pts[-1]
    Re = np.linalg.norm(end)
    e = end / Re
    body = pts[arc < arc[-1] - skip]
    if len(body):
        along = body @ e
        perp = np.linalg.norm(body - along[:, None] * e[None, :], axis=1)
        dist = np.where(along >= Re, perp, np.linalg.norm(body - end, axis=1))
        if dist.min() < D:
            return False, "lead-wire"
    s = np.linspace(Re, lead_to, 200)[:, None] * e[None, :]
    if np.sqrt((np.hypot(s[:, 0], s[:, 2]) - loop_radius) ** 2 + s[:, 1] ** 2).min() < D:
        return False, "lead-loop"
    return True, ""


def smooth_through(vertices, t0, per=40):
    """C^1 cubic Hermite curve through polyline vertices (centripetal-style
    chord parameter, finite-difference tangents, first tangent along t0),
    sampled `per` points per span."""
    v = np.asarray(vertices, float)
    u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))])
    m = np.zeros_like(v)
    m[1:-1] = (v[2:] - v[:-2]) / (u[2:] - u[:-2])[:, None]
    m[0] = t0 / np.linalg.norm(t0)
    m[-1] = (v[-1] - v[-2]) / (u[-1] - u[-2])
    out = []
    for i in range(len(v) - 1):
        h = u[i + 1] - u[i]
        s = np.linspace(0, 1, per, endpoint=False)[:, None]
        h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
        out.append(h00 * v[i] + h10 * h * m[i] + h01 * v[i + 1] + h11 * h * m[i + 1])
    out.append(v[-1:])
    return np.vstack(out)


def fair_reasons(pts, D=0.10, skip=0.30, R_min=0.5, R_max=8.0, kappa_max=10.0, loop_radius=2.0, lead_to=6.0):
    """Every requirement the wire fails (fair_check stops at the first)."""
    out = set()
    pts = np.asarray(pts, float)
    seg = np.diff(pts, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    R = np.linalg.norm(pts, axis=1)
    if R.min() < R_min or R.max() > R_max:
        out.add("distance")
    d = seg / ln[:, None]
    ang = np.arccos(np.clip(np.sum(d[:-1] * d[1:], axis=1), -1, 1))
    if np.max(ang / (0.5 * (ln[:-1] + ln[1:]))) > kappa_max:
        out.add("bend")
    arc = np.concatenate([[0.0], np.cumsum(ln)])
    far = pts[arc > skip]
    if len(far) and np.sqrt((np.hypot(far[:, 0], far[:, 2]) - loop_radius) ** 2 + far[:, 1] ** 2).min() < D:
        out.add("wire-loop")
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
    if np.any((np.abs(arc[:, None] - arc[None, :]) > skip) & (d2 < D * D)):
        out.add("wire-wire")
    end = pts[-1]
    Re = np.linalg.norm(end)
    e = end / Re
    body = pts[arc < arc[-1] - skip]
    if len(body):
        along = body @ e
        perp = np.linalg.norm(body - along[:, None] * e[None, :], axis=1)
        if np.where(along >= Re, perp, np.linalg.norm(body - end, axis=1)).min() < D:
            out.add("lead-wire")
    s = np.linspace(Re, lead_to, 200)[:, None] * e[None, :]
    if np.sqrt((np.hypot(s[:, 0], s[:, 2]) - loop_radius) ** 2 + s[:, 1] ** 2).min() < D:
        out.add("lead-loop")
    return out
