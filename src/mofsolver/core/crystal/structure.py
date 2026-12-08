# structure.py
"""Crystal structure in fractional coordinates, as stored in the dataset records."""

from typing import NamedTuple

import numpy as np
from ase import Atoms


class Structure(NamedTuple):
    atomic_numbers: np.ndarray  # [N] int64
    lattice: np.ndarray  # [3, 3] float64, rows are the cell vectors
    fractional: np.ndarray  # [N, 3] float64, wrapped into [0, 1)

    @classmethod
    def from_record(cls, record: dict) -> "Structure":
        """From the keys 'atom_type', 'lattice_matrix' and 'atom_frac_pos' of a record (docs/DATA.md)."""
        atomic_numbers = np.asarray(record["atom_type"], dtype=np.int64)  # [N]
        lattice = np.asarray(record["lattice_matrix"], dtype=np.float64)  # [3, 3]
        fractional = np.asarray(record["atom_frac_pos"], dtype=np.float64) % 1.0  # [N, 3]
        assert lattice.shape == (3, 3) and fractional.shape == (len(atomic_numbers), 3)
        return cls(atomic_numbers, lattice, fractional)

    def to_atoms(self) -> Atoms:
        cartesian = self.fractional @ self.lattice  # [N, 3]
        return Atoms(numbers=self.atomic_numbers, positions=cartesian, cell=self.lattice, pbc=True)
