# reference_lattices.py
"""Centring index and primitive lattice of a stored reference structure (spglib, symprec 0.1), used by the lattice
criterion."""

import gzip
import pickle

import numpy as np
import spglib
from pymatgen.core import Element

SYMMETRY_TOLERANCE = 0.1
INTEGRAL_TOLERANCE = 1e-3


class ReferenceLattices:
    @staticmethod
    def spglib_cell(raw: bytes) -> tuple[str, tuple[np.ndarray, np.ndarray, list[int]]]:
        """(name, spglib cell) of a stored record; element symbols are converted to atomic numbers."""
        record = pickle.loads(gzip.decompress(raw))
        numbers = record["atom_type"]
        if not isinstance(numbers[0], (int, np.integer)):
            numbers = [Element(symbol).Z for symbol in numbers]
        return record["filename"], (
            np.asarray(record["lattice_matrix"], float),
            np.asarray(record["atom_frac_pos"], float),
            list(numbers),
        )

    @staticmethod
    def centring(raw: bytes) -> tuple[str, int | None]:
        name, cell = ReferenceLattices.spglib_cell(raw)
        primitive = spglib.find_primitive(cell, symprec=SYMMETRY_TOLERANCE)
        if primitive is None:
            return name, None
        return name, int(round(abs(np.linalg.det(cell[0])) / abs(np.linalg.det(primitive[0]))))

    @staticmethod
    def primitive_change(raw: bytes) -> tuple[str, np.ndarray | None]:
        name, cell = ReferenceLattices.spglib_cell(raw)
        standard = spglib.standardize_cell(cell, to_primitive=True, no_idealize=True, symprec=SYMMETRY_TOLERANCE)
        if standard is None:
            return name, None
        change = cell[0] @ np.linalg.inv(np.asarray(standard[0], float))  # [3, 3]
        integral = np.rint(change)
        return (
            (name, integral.astype(np.int64)) if np.abs(change - integral).max() <= INTEGRAL_TOLERANCE else (name, None)
        )
