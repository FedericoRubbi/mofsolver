# truth.py
"""True reflections, cell and primitive lattices of one structure."""

from typing import NamedTuple

import numpy as np


class Truth(NamedTuple):
    hkl: np.ndarray  # [m, 3] labels of the observable reflections
    two_theta: np.ndarray  # [m]
    intensity: np.ndarray  # [m]
    cell: np.ndarray  # [6]
    # integer C whose columns span the true primitive reciprocal lattice in the stored basis
    primitives: list[np.ndarray]
