# cell_parameters.py
"""Cell parameters (a, b, c, alpha, beta, gamma) in A and degrees, from a lattice matrix or from a metric tensor."""

import numpy as np


def cell_parameters(lattice: np.ndarray) -> np.ndarray:
    """From the rows a, b, c of the lattice: lengths and the angles arccos(b.c / bc), arccos(a.c / ac), arccos(a.b /
    ab)."""
    lattice = np.asarray(lattice, np.float64)
    assert lattice.shape == (3, 3)
    a, b, c = np.linalg.norm(lattice, axis=1)
    cosines = [lattice[1] @ lattice[2] / (b * c), lattice[0] @ lattice[2] / (a * c), lattice[0] @ lattice[1] / (a * b)]
    return np.array([a, b, c, *np.degrees(np.arccos(np.clip(cosines, -1, 1)))], np.float64)  # [6]


def cell_parameters_from_metric(metric: np.ndarray) -> np.ndarray:
    """From the metric tensor G = L L^T: a = sqrt(G_11), ..., alpha = arccos(G_23 / bc), ..."""
    assert metric.shape == (3, 3)
    a, b, c = np.sqrt(np.diag(metric))
    return np.array(
        [
            a,
            b,
            c,
            np.degrees(np.arccos(metric[1, 2] / (b * c))),
            np.degrees(np.arccos(metric[0, 2] / (a * c))),
            np.degrees(np.arccos(metric[0, 1] / (a * b))),
        ]
    )  # [6]
