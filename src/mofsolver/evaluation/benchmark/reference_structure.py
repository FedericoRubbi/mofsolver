# reference_structure.py
"""Deposited structure of a benchmark target with its stored pattern."""

from typing import NamedTuple

import numpy as np


class ReferenceStructure(NamedTuple):
    atomic_numbers: np.ndarray  # [N] int64
    lattice: np.ndarray  # [3, 3] float64
    fractional: np.ndarray  # [N, 3] float64, wrapped
    two_theta: np.ndarray  # [G] float64, pattern grid
    intensity: np.ndarray  # [G] float64, stored pattern
    name: str
