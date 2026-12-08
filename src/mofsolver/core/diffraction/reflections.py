# reflections.py
"""Reflections of a cell inside a 2-theta window, selected as in pymatgen's XRDCalculator."""

import math

import numpy as np

MAX_REFLECTIONS = 20_000


class ReflectionList:
    """Integer hkl of one Friedel half-space with g_min <= |g_hkl| <= g_max, where |g| = 2 sin(theta) / lambda and g_hkl
    = hkl B with the reciprocal basis B = (L^-1)^T (no factor 2 pi)."""

    def __init__(self, lattice: np.ndarray, two_theta_range: tuple[float, float], wavelength: float) -> None:
        lattice = np.asarray(lattice, float)
        assert lattice.shape == (3, 3)
        reciprocal = np.linalg.inv(lattice).T  # [3, 3]
        g_min, g_max = [2 * math.sin(math.radians(two_theta / 2)) / wavelength for two_theta in two_theta_range]
        volume = abs(np.linalg.det(lattice))
        expected = 4 / 3 * math.pi * g_max**3 * volume  # reciprocal points inside the sphere |g| <= g_max
        if expected > MAX_REFLECTIONS:
            raise ValueError(f"cell volume {volume:.3g} A^3 gives ~{expected:.3g} reflections")
        h_max = np.ceil(g_max * np.linalg.norm(lattice, axis=1)).astype(int)  # |h| <= |g| |a|
        ranges = [np.arange(-bound, bound + 1) for bound in h_max]
        hkl = np.stack(np.meshgrid(*ranges, indexing="ij"), -1).reshape(-1, 3)  # [K, 3]
        h, k, l = hkl.T  # noqa: E741
        hkl = hkl[(h > 0) | ((h == 0) & (k > 0)) | ((h == 0) & (k == 0) & (l > 0))]  # [K', 3]
        g = np.linalg.norm(hkl @ reciprocal, axis=1)  # [K']
        inside = (g <= g_max) & (g >= g_min)
        self.hkl = hkl[inside]  # [M, 3]
        self.g = g[inside]  # [M]
        assert self.hkl.shape == (len(self.g), 3)

    def __len__(self) -> int:
        return len(self.g)
