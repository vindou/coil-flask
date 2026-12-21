"""Routing environments (Phase 5, R5): fixed geometry the wire must pass.

The supply loop (radius 2 about A, in the x-z plane) and the junction sit
inside a spherical shell, R_IN <= |x| <= R_OUT, which the wire may cross only
through conical holes.  The lead is radial, so the wire has to end outside the
shell.  Obstacles are callables x (N, 3) -> d (N,) that never exceed the true
distance to the solid and are zero exactly inside it, so "d - half length of a
sub-arc >= D" certifies clearance for the whole sub-arc.

Levels (defined before any method was run):
  1  three holes of half-angle 22 degrees
  2  three holes of half-angle 13 degrees
  3  one hole of half-angle 13 degrees, 90 to 150 degrees round from the junction
  4  level 3 plus a wall of balls across the direct way from the junction to the hole
Ends:
  exit      the wire ends anywhere at |x| >= R_END with a radial outward tangent
  terminal  the wire ends at R_TERMINAL on the axis of a designated hole, tangent radial
"""
import numpy as np

R_IN, R_OUT = 2.25, 2.45
R_END = 2.65
R_TERMINAL = 2.75
LEVELS = {1: dict(holes=3, alpha=22.0), 2: dict(holes=3, alpha=13.0), 3: dict(holes=1, alpha=13.0),
          4: dict(holes=1, alpha=13.0, wall=True)}
THETA0 = np.deg2rad(40.0)
JUNCTION = 2.0 * np.array([np.sin(THETA0), 0.0, np.cos(THETA0)])
JUNCTION_TANGENT = np.array([-np.cos(THETA0), 0.0, np.sin(THETA0)])


def shell_distance(axes, alpha):
    """Lower bound on the distance to the shell with conical holes about `axes` (K, 3), half-angle alpha (radians)."""
    axes = np.atleast_2d(np.asarray(axes, float))

    def dist(x):
        x = np.atleast_2d(x)
        r = np.linalg.norm(x, axis=1)
        band = np.maximum(np.maximum(R_IN - r, r - R_OUT), 0.0)
        cosang = np.clip((x @ axes.T) / np.maximum(r, 1e-12)[:, None], -1.0, 1.0)
        gap = alpha - np.arccos(cosang)                       # > 0 inside a hole's cone
        cone = np.where(gap > 0, r[:, None] * np.sin(np.minimum(gap, 0.5 * np.pi)), 0.0).max(axis=1)
        return np.maximum(band, cone)
    return dist


def balls_distance(centres, radii):
    centres, radii = np.asarray(centres, float), np.asarray(radii, float)

    def dist(x):
        x = np.atleast_2d(x)
        return np.maximum((np.linalg.norm(x[:, None, :] - centres[None, :, :], axis=2) - radii[None, :]).min(axis=1), 0.0)
    return dist


def _loop_distance(x):
    return np.sqrt((np.hypot(x[:, 0], x[:, 2]) - 2.0) ** 2 + x[:, 1] ** 2)


def make_task(level, idx):
    """Environment of one task: dict(level, axes, alpha, obstacles, balls, terminal, hole)."""
    cfg = LEVELS[level]
    rng = np.random.default_rng(700000 * level + idx)
    e0 = JUNCTION / np.linalg.norm(JUNCTION)
    alpha = np.deg2rad(cfg["alpha"])
    start = JUNCTION[None, :] + np.linspace(0.0, 0.4, 9)[:, None] * JUNCTION_TANGENT[None, :]
    while True:
        axes = []
        while len(axes) < cfg["holes"]:
            a = rng.normal(size=3)
            a /= np.linalg.norm(a)
            ang = np.degrees(np.arccos(np.clip(a @ e0, -1, 1)))
            lo, hi = (30.0, 150.0) if cfg["holes"] > 1 else (90.0, 150.0)
            if not lo <= ang <= hi:
                continue
            if cfg.get("wall") and abs(a[1]) < 0.5:
                continue
            if any(np.degrees(np.arccos(np.clip(a @ b, -1, 1))) < 50.0 for b in axes):
                continue
            axes.append(a)
        axes = np.array(axes)
        balls = None
        if cfg.get("wall"):
            # three radial posts of balls across the great arc from the junction to the hole, at its middle
            mid = e0 + axes[0]
            mid /= np.linalg.norm(mid)
            side = np.cross(e0, axes[0])
            side /= np.linalg.norm(side)
            cs, rs = [], []
            for off in (-0.36, 0.0, 0.36):
                d = mid + off * side
                d /= np.linalg.norm(d)
                for rad in (1.0, 1.4, 1.8, 2.2):
                    cs.append(rad * d)
                    rs.append(0.3)
            cs, rs = np.array(cs), np.array(rs)
            if np.any(_loop_distance(cs) < rs + 0.15) or np.any(np.linalg.norm(start[:, None, :] - cs[None, :, :], axis=2) < rs[None, :] + 0.3):
                continue
            balls = (cs, rs)
        break
    obstacles = [shell_distance(axes, alpha)] + ([balls_distance(*balls)] if balls is not None else [])
    hole = int(idx % len(axes))
    return dict(level=level, idx=idx, axes=axes, alpha=float(alpha), obstacles=obstacles,
                balls=None if balls is None else np.hstack([balls[0], balls[1][:, None]]),
                hole=hole, terminal=(R_TERMINAL * axes[hole], axes[hole].copy()))


def signed_distance(task):
    """For penalties: the same lower bound outside the obstacles, and minus the depth inside them
    (distance to the nearest face of the shell or wall of a hole; for balls, to the surface)."""
    axes, alpha = task["axes"], task["alpha"]
    lower = obstacle_distance(task)
    balls = task["balls"]

    def dist(x):
        x = np.atleast_2d(x)
        d = lower(x)
        r = np.linalg.norm(x, axis=1)
        ang = np.arccos(np.clip((x @ axes.T) / np.maximum(r, 1e-12)[:, None], -1.0, 1.0))
        depth = np.minimum(np.minimum(r - R_IN, R_OUT - r), (r[:, None] * np.sin(np.clip(ang - alpha, 0.0, 0.5 * np.pi))).min(axis=1))
        d = np.where(depth > 0, -depth, d)
        if balls is not None:
            db = (np.linalg.norm(x[:, None, :] - balls[None, :, :3], axis=2) - balls[None, :, 3]).min(axis=1)
            d = np.where(db < 0, np.minimum(d, db), d)
        return d
    return dist


def obstacle_distance(task):
    obs = task["obstacles"]
    return lambda x: np.min([o(x) for o in obs], axis=0)


def lead_points(end, lead_to=6.0, n=400):
    Re = np.linalg.norm(end)
    return np.linspace(Re, max(lead_to, Re + 1.0), n)[:, None] * (end / Re)[None, :]


def route_ok(pts, task, kind, D=0.10):
    """Sampled test of a wire (points in order) against the environment.  Returns (ok, reason)."""
    dist = obstacle_distance(task)
    if dist(pts).min() < D:
        return False, "wire-obstacle"
    if dist(lead_points(pts[-1])).min() < D:
        return False, "lead-obstacle"
    if kind == "exit" and np.linalg.norm(pts[-1]) < R_END:
        return False, "ends inside"
    if kind == "terminal" and np.linalg.norm(pts[-1] - task["terminal"][0]) > 1e-6:
        return False, "not at terminal"
    return True, ""
