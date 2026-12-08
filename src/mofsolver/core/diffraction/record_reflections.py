# record_reflections.py
"""Reflections of a record with their Miller indices (pymatgen, Cu Ka, 3-30 degrees): the 640 most intense, sorted by
2theta, zero-padded."""

import gzip
import pickle
import warnings
from typing import ClassVar

import numpy as np

from mofsolver.core.crystal.cell_parameters import cell_parameters

from .bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN

MAX_STICKS = 640


class RecordReflections:
    """Workers call `start` once (the pymatgen calculator); `of` returns the sticks of a gzipped record pickle, or
    {"__error__": message}."""

    calculator: ClassVar[object | None] = None

    @classmethod
    def start(cls) -> None:
        from pymatgen.analysis.diffraction.xrd import XRDCalculator

        warnings.filterwarnings("ignore")
        cls.calculator = XRDCalculator(wavelength="CuKa")

    @classmethod
    def reflections(cls, lattice: np.ndarray, atomic_numbers: np.ndarray, fractional: np.ndarray) -> tuple:
        """(2theta [n], I_rel [n], hkl [n, 3] int16); every coincident group is represented by its first reflection,
        and the four-index (h, k, i, l) of hexagonal cells becomes (h, k, l)."""
        from pymatgen.core import Lattice, Structure

        structure = Structure(Lattice(lattice), [int(z) for z in atomic_numbers], fractional)
        pattern = cls.calculator.get_pattern(structure, two_theta_range=(TWO_THETA_MIN, TWO_THETA_MAX), scaled=True)
        hkl = np.zeros((len(pattern.x), 3), dtype=np.int16)
        for i, group in enumerate(pattern.hkls):
            try:
                indices = tuple(group[0]["hkl"] if isinstance(group, (list, tuple)) else group["hkl"])
            except (KeyError, IndexError, TypeError):
                continue
            hkl[i] = indices if len(indices) == 3 else (indices[0], indices[1], indices[3])
        return np.asarray(pattern.x, dtype=np.float64), np.asarray(pattern.y, dtype=np.float64), hkl

    @staticmethod
    def padded(positions: np.ndarray, intensities: np.ndarray, hkl: np.ndarray) -> tuple:
        """The MAX_STICKS most intense reflections by 2theta, intensities relative to the strongest kept one."""
        if len(positions) > MAX_STICKS:
            keep = np.argsort(intensities)[-MAX_STICKS:]
            positions, intensities, hkl = positions[keep], intensities[keep], hkl[keep]
        order = np.argsort(positions)
        positions, intensities, hkl = positions[order], intensities[order], hkl[order]
        count = len(positions)
        padded_positions, padded_intensities = np.zeros(MAX_STICKS, np.float32), np.zeros(MAX_STICKS, np.float32)
        padded_hkl = np.zeros((MAX_STICKS, 3), np.int16)
        padded_positions[:count], padded_hkl[:count] = positions, hkl
        padded_intensities[:count] = intensities / (intensities.max() if count and intensities.max() > 0 else 1.0)
        return padded_positions, padded_intensities, padded_hkl, count

    @classmethod
    def of(cls, blob: bytes) -> dict:
        try:
            record = pickle.loads(gzip.decompress(blob))
            lattice = np.asarray(record["lattice_matrix"], dtype=np.float64)
            atomic_numbers = np.asarray(record["atom_type"], dtype=np.int64)
            fractional = np.asarray(record["atom_frac_pos"], dtype=np.float64)
            positions, intensities, hkl, count = cls.padded(*cls.reflections(lattice, atomic_numbers, fractional))
            return {
                "rec_id": str(record["filename"]),
                "st_p": positions,
                "st_v": intensities,
                "st_h": hkl,
                "st_n": np.int32(count),
                "lattice": cell_parameters(lattice).astype(np.float32),
                "n_atoms": np.int32(len(atomic_numbers)),
            }
        except Exception as error:  # noqa: BLE001  (pymatgen fails in many ways on broken records; recorded)
            return {"__error__": f"{type(error).__name__}: {error}"}
