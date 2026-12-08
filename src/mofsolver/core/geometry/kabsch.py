# kabsch.py
"""Optimal rotation of one centred point set onto another (Kabsch): from H = X^T Y = U S V^T, R = V diag(1, 1, d) U^T
with d = sign det(V U^T), which excludes reflections; X R^T is closest to Y."""

import numpy as np


def kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """(R [3, 3], rmsd) for centred point sets source, target [m, 3] in corresponding order."""
    assert source.shape == target.shape and source.shape[1] == 3
    u, _, vt = np.linalg.svd(source.T @ target)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, sign]) @ u.T  # [3, 3]
    return rotation, float(np.sqrt(((source @ rotation.T - target) ** 2).sum(1).mean()))
