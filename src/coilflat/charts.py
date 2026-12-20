"""Charts for the tau gauge: any axis through A, either side.

A chart is an orthogonal map M = sigma * Q with Q a rotation taking the chart
axis to z and sigma = +1 or -1.  Chart coordinates x_c = M x always have
z_c > 0 on the chart's side.  sigma = -1 is a point reflection through A,
which leaves the field unchanged; so fields transform with Q alone:

    wire:   x = M^T x_c          field:  b = Q^T b_c
"""
import numpy as np


def rotation_to_z(e):
    """Rotation Q with Q e = z for a unit vector e."""
    e = np.asarray(e, float) / np.linalg.norm(e)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(e, z)
    c = float(e @ z)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


class Chart:
    def __init__(self, axis, sigma=1.0):
        self.axis = np.asarray(axis, float) / np.linalg.norm(axis)
        self.Q = rotation_to_z(self.axis)
        self.sigma = float(sigma)
        self.M = self.sigma * self.Q

    def to_chart(self, x):
        return np.asarray(x) @ self.M.T

    def to_world(self, xc):
        return np.asarray(xc) @ self.M

    def field_to_chart(self, b):
        return np.asarray(b) @ self.Q.T

    def field_to_world(self, bc):
        return np.asarray(bc) @ self.Q

    def root(self, x, t):
        """Tau-gauge state (tau0, P0, dP0, direction) of a wire passing through
        world point x with unit tangent t.  direction = sign of dtau/ds."""
        xc, tc = self.to_chart(x), self.to_chart(t)
        R = np.linalg.norm(xc)
        z = xc[2]
        if z <= 0:
            raise ValueError("point is not on this chart's side")
        tau0 = z * z / R ** 3
        P0 = xc[:2] / z
        dP_ds = (tc[:2] * z - xc[:2] * tc[2]) / (z * z)
        dtau_ds = 2 * z * tc[2] / R ** 3 - 3 * z * z * (xc @ tc) / R ** 5
        return tau0, P0, dP_ds / dtau_ds, float(np.sign(dtau_ds)), abs(dtau_ds)
