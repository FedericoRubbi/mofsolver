# list_criteria.py
"""Scores of a labelled reflection list or a cell against the true lattice, independent of the setting (thesis, Section
'Lattice'): reflections and indices recovered, correct lattice (lat_ok), cell within 10 % (inv_match10)."""

from collections.abc import Collection

import numpy as np

from mofsolver.core.crystal.cell_metric import cell_from_metric, reciprocal_metric
from mofsolver.core.diffraction.bragg_geometry import quadratic_form, two_theta_from_q
from mofsolver.core.lattice.indexing.figure_of_merit import WINDOW
from mofsolver.core.lattice.indexing.list_cell_fit import ListCellFit
from mofsolver.core.lattice.setting_search import find_setting

LATTICE_TOLERANCE, MATCH_TOLERANCE, MATCH_CANDIDATES = 0.01, 0.25, 200
EDGE_MATCH, ANGLE_MATCH = 0.10, 10.0  # relative, degrees

Primitives = list[np.ndarray] | Collection[int] | int


class ListCriteria:
    @staticmethod
    def within_ten_percent(predicted: np.ndarray, true: np.ndarray) -> bool:
        error = np.abs(np.asarray(predicted) - np.asarray(true))  # [6]
        return bool((error[:3] / np.maximum(true[:3], 1e-6) < EDGE_MATCH).all() and (error[3:] < ANGLE_MATCH).all())

    @staticmethod
    def primitives_and_determinants(primitives: Primitives) -> tuple[list[np.ndarray] | None, set[int]]:
        """primitives: the integer matrices C whose columns span the true primitive reciprocal lattice in the stored
        basis (exact criterion), or a centring index or a set of them (volume-only criterion). Returns (matrices or
        None, the admissible |det T|)."""
        if isinstance(primitives, list) and primitives and hasattr(primitives[0], "shape"):
            return primitives, {1} | {int(round(abs(np.linalg.det(C.astype(float))))) for C in primitives}
        if isinstance(primitives, (set, frozenset, tuple, list)):
            return None, set(primitives) | {1}
        return None, {1, primitives}

    @staticmethod
    def same_lattice(setting: np.ndarray, primitives: list[np.ndarray] | None) -> bool:
        """A setting with |det T| > 1 means a predicted cell smaller than the stored one: it is the true lattice only if
        its reciprocal lattice (columns of T) is exactly the primitive one (columns of some C), i.e. C^-1 T integral
        with |det| 1. Volume alone does not suffice: a/2 x b x c of a C-centred cell has the volume of the primitive
        cell."""
        assert setting.shape == (3, 3)
        determinant = int(round(abs(np.linalg.det(setting.astype(float)))))
        if determinant == 1 or primitives is None:
            return True
        for C in primitives:
            if int(round(abs(np.linalg.det(C.astype(float))))) != determinant:
                continue
            X = np.linalg.solve(C.astype(float), setting.astype(float))  # [3, 3]
            if np.abs(X - np.rint(X)).max() < 1e-6 and int(round(abs(np.linalg.det(np.rint(X))))) == 1:
                return True
        return False

    @classmethod
    def score(
        cls,
        hkl: np.ndarray,
        two_theta: np.ndarray,
        intensity: np.ndarray,
        true_hkl: np.ndarray,
        true_two_theta: np.ndarray,
        true_cell: np.ndarray,
        primitives: Primitives,
        cell: np.ndarray | None = None,
    ) -> dict:
        """One predicted list against the true one; `cell` (in the basis of the predicted labels) skips the fit."""
        assert np.shape(hkl) == (len(two_theta), 3) and np.shape(true_hkl) == (len(true_two_theta), 3)
        out = {"n_pred": len(two_theta), "n_true": len(true_two_theta)}
        true_metric = reciprocal_metric(true_cell)  # [3, 3]
        if cell is None and len(two_theta) >= 2:
            cell, _ = ListCellFit.intensity_weighted_fit(hkl, two_theta, intensity)
        if len(two_theta) and len(true_two_theta):
            near = np.abs(two_theta[:, None] - true_two_theta[None, :]) <= WINDOW  # [n, m]
        else:
            near = np.zeros((len(two_theta), len(true_two_theta)), bool)
        same = near & (np.abs(hkl[:, None, :] - true_hkl[None, :, :]).sum(2) == 0)  # [n, m]
        out.update(
            tt_tp_pred=int(near.any(1).sum()),
            tt_tp_true=int(near.any(0).sum()),
            ex_tp_pred=int(same.any(1).sum()),
            ex_tp_true=int(same.any(0).sum()),
        )
        out.update(
            lat_ok=False, inv_tp_pred=0, inv_tp_true=0, inv_match10=False, fit_ok=cell is not None, self_consistent=0.0
        )
        if cell is None:
            return out
        fitted = reciprocal_metric(cell)  # [3, 3]
        # label-free self-consistency: the fraction of labels that land within the window of their own peak under the
        # fit
        if len(two_theta):
            out["self_consistent"] = float(
                (np.abs(two_theta_from_q(quadratic_form(hkl, fitted)) - two_theta) <= WINDOW).mean()
            )
        matrices, determinants = cls.primitives_and_determinants(primitives)
        setting, _ = find_setting(true_metric, fitted, eps=LATTICE_TOLERANCE, dets=determinants)
        if setting is not None and cls.same_lattice(setting, matrices):
            out["lat_ok"] = True
            relabelled = two_theta_from_q(quadratic_form(hkl @ setting.T, true_metric))  # [n]
            good = near & (np.abs(relabelled[:, None] - true_two_theta[None, :]) <= WINDOW)
            out["inv_tp_pred"], out["inv_tp_true"] = int(good.any(1).sum()), int(good.any(0).sum())
        loose, _ = find_setting(true_metric, fitted, eps=MATCH_TOLERANCE, dets=determinants, max_cand=MATCH_CANDIDATES)
        if loose is not None and cls.same_lattice(loose, matrices):
            true_in_basis = cell_from_metric(np.linalg.inv(loose.T @ true_metric @ loose))
            out["inv_match10"] = true_in_basis is not None and cls.within_ten_percent(cell, true_in_basis)
        return out
