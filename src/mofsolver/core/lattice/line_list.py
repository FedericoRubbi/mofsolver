# line_list.py
"""Allowed lines of a cell: integer h, one of each Friedel pair, with 0 < Q(h) <= Q_max, sorted by Q."""

import numpy as np

from mofsolver.core.diffraction.bragg_geometry import quadratic_form

MAX_LINES = 60_000


def allowed_lines(reciprocal_metric: np.ndarray, q_max: float) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(hkl [M, 3], Q [M]), or (None, None) when the box |h_i| <= sqrt(Q_max G_ii) + 1 holds more than 8 MAX_LINES
    points."""
    assert reciprocal_metric.shape == (3, 3)
    metric = np.linalg.inv(reciprocal_metric)  # [3, 3]
    bounds = np.floor(np.sqrt(q_max * np.clip(np.diag(metric), 0, None))).astype(int) + 1  # [3]
    if np.prod(2 * bounds + 1) > 8 * MAX_LINES:
        return None, None
    ranges = [np.arange(-bound, bound + 1) for bound in bounds]
    hkl = np.stack(np.meshgrid(*ranges, indexing="ij"), -1).reshape(-1, 3)  # [K, 3]
    half = (hkl[:, 0] > 0) | ((hkl[:, 0] == 0) & ((hkl[:, 1] > 0) | ((hkl[:, 1] == 0) & (hkl[:, 2] > 0))))
    hkl = hkl[half]
    q = quadratic_form(hkl, reciprocal_metric)  # [K']
    keep = q <= q_max
    hkl, q = hkl[keep], q[keep]
    order = np.argsort(q)
    return hkl[order], q[order]
