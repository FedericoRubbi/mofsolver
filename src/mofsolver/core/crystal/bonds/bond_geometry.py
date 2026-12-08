# bond_geometry.py
"""Bond classes of the length thresholds, and the angle between two bond vectors."""

import numpy as np


def bond_class(z_i: int, z_j: int, metal_i: bool, metal_j: bool) -> str:
    if metal_i and metal_j:
        return "metal-metal"
    if metal_i or metal_j:
        return "metal-nonmetal"
    return "organic" if z_i in (1, 6) or z_j in (1, 6) else "other"


def angle(first: np.ndarray, second: np.ndarray) -> float:
    """Angle in degrees between two vectors [3]."""
    assert first.shape == second.shape == (3,)
    cosine = first @ second / (np.linalg.norm(first) * np.linalg.norm(second) + 1e-12)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))
