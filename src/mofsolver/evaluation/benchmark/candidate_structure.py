# candidate_structure.py
"""Geometry of one candidate slot and the conventions applied before it is compared with anything."""

from collections import Counter
from collections.abc import Sequence

import numpy as np
from ase.data import chemical_symbols
from pymatgen.core import Composition, Lattice, Structure

MIN_VOLUME_PER_ATOM, MAX_VOLUME_PER_ATOM = 0.5, 1e3  # A^3: outside this range a cell is degenerate


class CandidateStructure:
    def __init__(self, atomic_numbers: Sequence[int], lattice: np.ndarray, fractional: np.ndarray) -> None:
        self.atomic_numbers = np.asarray(atomic_numbers)
        self.lattice = np.asarray(lattice, float)
        self.fractional = np.asarray(fractional, float)
        assert self.lattice.shape == (3, 3) and self.fractional.shape == (len(self.atomic_numbers), 3)

    def has_plausible_volume(self) -> bool:
        """Finite cell with 0.5 <= V / N <= 1000 A^3."""
        n = len(self.atomic_numbers)
        volume = abs(np.linalg.det(self.lattice)) if np.isfinite(self.lattice).all() else 0.0
        return bool(MIN_VOLUME_PER_ATOM * n <= volume <= MAX_VOLUME_PER_ATOM * n)

    def has_plausible_cell(self) -> bool:
        """Plausible volume and finite coordinates."""
        return self.has_plausible_volume() and bool(np.isfinite(self.fractional).all())

    def right_handed(self) -> tuple[np.ndarray, np.ndarray]:
        """(lattice, fractional) with a left-handed basis mirrored: c -> -c and z -> -z describe the same crystal."""
        lattice, fractional = self.lattice, self.fractional
        if np.linalg.det(lattice) < 0:
            lattice = lattice.copy()
            lattice[2] *= -1
            fractional = fractional.copy()
            fractional[:, 2] = -fractional[:, 2]
        return lattice, fractional

    def pymatgen(self) -> Structure:
        lattice, fractional = self.right_handed()
        return Structure(Lattice(lattice), [int(v) for v in self.atomic_numbers], np.asarray(fractional, float) % 1.0)

    @staticmethod
    def reduced_formula(atomic_numbers: Sequence[int]) -> str:
        return Composition(Counter(chemical_symbols[int(v)] for v in atomic_numbers)).reduced_formula
