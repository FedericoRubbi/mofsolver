# lattice_criteria.py
"""Lattice criteria, independent of the setting (thesis, Section 'Lattice'). Every candidate cell holds the composition
of the stored cell, so that a correct cell is an index-k superlattice of the primitive lattice of the reference. lat_ok:
the same lattice within 1 % on the reciprocal metric; match_5 / match_10: edges within 5 / 10 % and angles within 5 / 10
degrees in some setting."""

import numpy as np
import spglib
from pymatgen.core import Lattice

from mofsolver.core.crystal.cell_parameters import cell_parameters_from_metric
from mofsolver.core.lattice.setting_search import find_setting

LATTICE_TOLERANCE, MATCH_TOLERANCE, MATCH_CANDIDATES = 0.01, 0.25, 200
NO_MATCH = dict(lat_ok=False, match_5=False, match_10=False, vol_err=None, edge_err=None, angle_err=None)


class LatticeCriteria:
    @staticmethod
    def primitive(
        atomic_numbers: np.ndarray, lattice: np.ndarray, fractional: np.ndarray, symprec: float = 0.01
    ) -> tuple[np.ndarray, int]:
        """Primitive lattice (rows) of the reference structure (spglib) and k = N / N_primitive."""
        cell = (np.asarray(lattice, float), np.asarray(fractional, float) % 1.0, np.asarray(atomic_numbers, int))
        assert cell[0].shape == (3, 3) and cell[1].shape == (len(cell[2]), 3)
        primitive = spglib.find_primitive(cell, symprec=symprec)
        if primitive is None:
            return np.asarray(lattice, float), 1
        k = int(round(len(atomic_numbers) / len(primitive[2])))
        return np.asarray(primitive[0], float), max(k, 1)

    @staticmethod
    def reciprocal_metric(lattice: np.ndarray) -> np.ndarray:
        """G* = (L L^T)^-1."""
        lattice = np.asarray(lattice, float)
        assert lattice.shape == (3, 3)
        return np.linalg.inv(lattice @ lattice.T)  # [3, 3]

    @classmethod
    def metrics(cls, candidate: np.ndarray, reference: np.ndarray, primitive: np.ndarray, k: int) -> dict:
        out = dict(NO_MATCH)
        candidate = np.asarray(candidate, float)
        assert candidate.shape == np.shape(reference) == np.shape(primitive) == (3, 3)
        if not np.isfinite(candidate).all() or abs(np.linalg.det(candidate)) < 1e-6:
            return out
        candidate_volume, reference_volume = (
            abs(np.linalg.det(candidate)),
            abs(np.linalg.det(np.asarray(reference, float))),
        )
        out["vol_err"] = float(abs(candidate_volume - reference_volume) / reference_volume)
        try:
            reduced = Lattice(candidate).get_niggli_reduced_lattice()
            reduced_reference = Lattice(np.asarray(reference, float)).get_niggli_reduced_lattice()
            out["edge_err"] = float(np.mean(np.abs(np.array(reduced.abc) - np.array(reduced_reference.abc))))
            out["angle_err"] = float(np.mean(np.abs(np.array(reduced.angles) - np.array(reduced_reference.angles))))
        except Exception:  # noqa: BLE001
            pass
        candidate_metric, primitive_metric = cls.reciprocal_metric(candidate), cls.reciprocal_metric(primitive)
        try:
            setting, _ = find_setting(candidate_metric, primitive_metric, eps=LATTICE_TOLERANCE, dets={k})
            out["lat_ok"] = setting is not None
            loose, _ = find_setting(
                candidate_metric, primitive_metric, eps=MATCH_TOLERANCE, dets={k}, max_cand=MATCH_CANDIDATES
            )
        except Exception:  # noqa: BLE001
            return out
        if loose is not None:
            inverse = np.linalg.inv(loose.astype(float))  # [3, 3]
            true_metric = (
                inverse.T @ primitive_metric @ inverse
            )  # reciprocal metric of the true lattice in the candidate basis
            true = cell_parameters_from_metric(np.linalg.inv(true_metric))  # [6]
            predicted = cell_parameters_from_metric(candidate @ candidate.T)  # [6]
            relative = np.abs(predicted[:3] - true[:3]) / true[:3]
            angles = np.abs(predicted[3:] - true[3:])
            out["match_5"] = bool((relative <= 0.05).all() and (angles <= 5).all())
            out["match_10"] = bool((relative <= 0.10).all() and (angles <= 10).all())
        return out
