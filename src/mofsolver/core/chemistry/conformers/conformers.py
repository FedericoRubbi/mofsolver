# conformers.py
"""Conformers of one linker type and the outcome of their generation."""

from typing import NamedTuple

import numpy as np


class Conformers(NamedTuple):
    coordinates: np.ndarray | None  # [n_conformers, n_heavy, 3] float32, heavy atoms in canonical order, centred
    n_conformers: int
    status: str
    force_field: str  # 'mmff' | 'uff' | 'none'
