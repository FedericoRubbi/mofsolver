# cell_metric.py
"""Cell parameters and metric tensors G = L L^T (and G* = G^-1), checked for physical plausibility."""

import math

import numpy as np

MIN_EDGE, MAX_EDGE = 1.0, 300.0  # A
MIN_ANGLE, MAX_ANGLE = 20.0, 160.0  # degrees
VECTOR_ROWS, VECTOR_COLUMNS = (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)  # of (G11, G22, G33, G12, G13, G23)


def metric_from_cell(cell: np.ndarray) -> np.ndarray:
    """G of (a, b, c, alpha, beta, gamma): G_ij = a_i a_j cos(angle_ij)."""
    assert len(cell) == 6
    a, b, c, alpha, beta, gamma = [float(x) for x in cell]
    cos_alpha, cos_beta, cos_gamma = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    return np.array(
        [
            [a * a, a * b * cos_gamma, a * c * cos_beta],
            [a * b * cos_gamma, b * b, b * c * cos_alpha],
            [a * c * cos_beta, b * c * cos_alpha, c * c],
        ],
        dtype=np.float64,
    )


def reciprocal_metric(cell: np.ndarray) -> np.ndarray:
    """G* = G^-1 of a cell."""
    return np.linalg.inv(metric_from_cell(cell))  # [3, 3]


def cell_from_metric(metric: np.ndarray) -> np.ndarray | None:
    """(a, b, c, alpha, beta, gamma) of G, or None when G is not a metric (non-finite, non-positive lengths, |cos| >=
    1)."""
    assert metric.shape == (3, 3)
    diagonal = np.diag(metric)
    if np.any(~np.isfinite(metric)) or np.any(diagonal <= 0):
        return None
    a, b, c = np.sqrt(diagonal)
    cosines = np.array([metric[1, 2] / (b * c), metric[0, 2] / (a * c), metric[0, 1] / (a * b)])
    if np.any(np.abs(cosines) >= 1):
        return None
    return np.array([a, b, c, *np.degrees(np.arccos(cosines))])  # [6]


def is_plausible_cell(cell: np.ndarray | None) -> bool:
    """Edges 1-300 A and angles 20-160 degrees."""
    if cell is None:
        return False
    edges_ok = np.all((cell[:3] >= MIN_EDGE) & (cell[:3] <= MAX_EDGE))
    angles_ok = np.all((cell[3:] >= MIN_ANGLE) & (cell[3:] <= MAX_ANGLE))
    return bool(np.all(np.isfinite(cell)) and edges_ok and angles_ok)


def metric_to_vector(metric: np.ndarray) -> np.ndarray:
    """(G11, G22, G33, G12, G13, G23)."""
    assert metric.shape == (3, 3)
    return metric[VECTOR_ROWS, VECTOR_COLUMNS]  # [6]


def metric_from_vector(vector: np.ndarray) -> np.ndarray:
    """The symmetric 3 x 3 matrix of (G11, G22, G33, G12, G13, G23)."""
    v = np.asarray(vector, float)
    assert v.shape == (6,)
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])  # [3, 3]
