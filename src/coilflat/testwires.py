"""Random smooth test wires with exact derivatives of any order."""
import numpy as np


class TrigWire:
    """r(s) = c + sum_k a_k cos(k s) + d_k sin(k s), kept away from A = 0."""

    def __init__(self, rng, harmonics=3, offset=3.0, amp=0.6):
        c = rng.normal(size=3)
        self.c = offset * c / np.linalg.norm(c)
        k = np.arange(1, harmonics + 1)
        self.k = k
        self.a = amp * rng.normal(size=(harmonics, 3)) / k[:, None]
        self.d = amp * rng.normal(size=(harmonics, 3)) / k[:, None]

    def derivs(self, s, upto):
        """(len(s), 3, upto+1) stack of r^(0..upto)."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        out = np.zeros((len(s), 3, upto + 1))
        ks = self.k[None, :] * s[:, None]
        for j in range(upto + 1):
            ph = ks + j * np.pi / 2  # d^j/ds^j cos(ks) = k^j cos(ks + j pi/2)
            kj = self.k[None, :] ** j
            out[:, :, j] = (kj * np.cos(ph)) @ self.a + (kj * np.sin(ph)) @ self.d
        out[:, :, 0] += self.c
        return out

    def __call__(self, s):
        d = self.derivs(s, 1)
        return d[:, :, 0], d[:, :, 1]
