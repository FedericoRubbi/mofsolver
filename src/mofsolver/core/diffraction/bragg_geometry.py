# bragg_geometry.py
"""Positions of reflections: Q = |g|^2 = (2 sin(theta) / lambda)^2 and the quadratic form Q(h) = h^T G* h."""

import numpy as np

from .powder_pattern import CU_K_ALPHA

TWO_THETA_MIN, TWO_THETA_MAX = 3.0, 30.0  # degrees, the window of the dataset patterns


def q_from_two_theta(two_theta: np.ndarray) -> np.ndarray:
    return (2.0 * np.sin(np.radians(0.5 * np.asarray(two_theta, np.float64))) / CU_K_ALPHA) ** 2


def two_theta_from_q(q: np.ndarray) -> np.ndarray:
    sine = np.clip(0.5 * CU_K_ALPHA * np.sqrt(np.clip(np.asarray(q, np.float64), 0, None)), 0, 1)
    return 2.0 * np.degrees(np.arcsin(sine))


def quadratic_form(hkl: np.ndarray, reciprocal_metric: np.ndarray) -> np.ndarray:
    """Q(h) = h^T G* h over the last axis of hkl [..., 3]."""
    assert np.shape(hkl)[-1] == 3 and reciprocal_metric.shape == (3, 3)
    hkl = np.asarray(hkl, np.float64)
    return np.einsum("...i,ij,...j->...", hkl, reciprocal_metric, hkl)  # [...]
