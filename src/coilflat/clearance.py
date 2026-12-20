"""Clearance tests for the tau-gauge planner (PROGRESS.md M7 and N5).

Three kinds of test, none of which is an all-pairs search:

  fixed obstacles   closed-form distance from a point to a fixed edge (a loop,
                    a ray); depends on the point alone, so it is a state
                    constraint and can be applied edge by edge in the tree
  own wire          pair tests restricted to a tau window: two points closer
                    than D, both at distance >= R0 from A, differ in tau by at
                    most 2 D / (sqrt(3) (R0 - D/2)^2)
  radial lead       closed-form distance from the branch to the ray leaving
                    its end point; depends on where the branch ends, so it is
                    applied to finished branches only
"""
from dataclasses import dataclass, field

import numpy as np

GC = 2.0 / np.sqrt(3.0)


def circle_distance(center, normal, radius):
    """Distance from points to a circle (closed form)."""
    center = np.asarray(center, float)
    normal = np.asarray(normal, float) / np.linalg.norm(normal)

    def dist(x):
        d = np.asarray(x) - center
        h = d @ normal
        rho = np.linalg.norm(d - h[:, None] * normal[None, :], axis=1)
        return np.sqrt((rho - radius) ** 2 + h ** 2)
    return dist


@dataclass
class Clearance:
    D: float = 0.10
    skip: float = 0.30                 # arc length around a shared point that is exempt
    obstacles: list = field(default_factory=list)   # callables: points (N, 3) -> distances (N,)
    lead_to: float = 6.0               # radial lead runs from the branch end out to this distance; 0 = no lead
    to_world: object = None            # optional map from chart to world coordinates

    def window(self, R0):
        return GC / (R0 - self.D / 2) ** 2 * self.D

    def _world(self, x):
        return x if self.to_world is None else self.to_world(x)

    def points_ok(self, x, arc):
        """Fixed obstacles, for points with arc length `arc` from the start."""
        far = arc > self.skip
        if not far.any():
            return True
        xw = self._world(x[far])
        return all(np.all(ob(xw) >= self.D) for ob in self.obstacles)

    def pairs_ok(self, x, arc, tau, y, arc_y, tau_y, width):
        """New points x against earlier points y of the same branch, using only
        pairs inside the tau window and farther apart than `skip` along the wire."""
        if len(y) == 0:
            return True, 0
        m = (np.abs(tau[:, None] - tau_y[None, :]) <= width) & (np.abs(arc[:, None] - arc_y[None, :]) > self.skip)
        n = int(m.sum())
        if n == 0:
            return True, 0
        d2 = ((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=2)
        return (not np.any(m & (d2 < self.D ** 2))), n

    def branch_ok(self, br, per_interval=30):
        """Full test of a finished branch.  Returns (ok, reason, pair tests used)."""
        taus = br.sample_taus(per_interval)
        x = br.wire(taus, order=0)[:, :, 0]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
        if not self.points_ok(x, arc):
            return False, "fixed obstacle", 0
        width = self.window(np.linalg.norm(x, axis=1).min())
        ok, n = self.pairs_ok(x, arc, taus, x, arc, taus, width)
        if not ok:
            return False, "own wire", n
        if self.lead_to > 0:
            end = x[-1]
            Re = np.linalg.norm(end)
            e = end / Re
            body = x[arc < arc[-1] - self.skip]
            along = body @ e
            perp = np.linalg.norm(body - along[:, None] * e[None, :], axis=1)
            dist = np.where(along >= Re, perp, np.linalg.norm(body - end, axis=1))
            if np.any(dist < self.D):
                return False, "lead to branch", n
            s = np.linspace(Re, self.lead_to, 200)
            lead = self._world(s[:, None] * e[None, :])
            if not all(np.all(ob(lead) >= self.D) for ob in self.obstacles):
                return False, "lead to fixed obstacle", n
        return True, "", n
