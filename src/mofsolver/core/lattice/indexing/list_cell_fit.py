# list_cell_fit.py
"""The cell of an indexed reflection list (thesis, Section 'From a list to a cell'): least squares on 1/d^2 = h^T G* h,
made robust by iteratively reweighted least squares with Cauchy weights, and constrained by the crystal system chosen by
the Bayesian information criterion."""

import math

import numpy as np

from mofsolver.core.crystal.cell_metric import cell_from_metric, metric_from_cell
from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN, quadratic_form, two_theta_from_q
from mofsolver.core.diffraction.powder_pattern import CU_K_ALPHA
from mofsolver.core.lattice.crystal_systems import CRYSTAL_SYSTEMS

WINDOW_MARGIN = 0.5  # degrees accepted beyond the window
ROBUST_ROUNDS = 3
MAD_TO_SIGMA = 1.4826


class ListCellFit:
    """Parameters p = (G*11, G*22, G*33, 2 G*12, 2 G*13, 2 G*23); every crystal system is a linear subspace p = C q, so
    that its fit is one least-squares problem on A C. The robust weights come from the triclinic fit and are shared by
    all systems, so that their BIC values are comparable; a system needs more reflections than parameters."""

    @staticmethod
    def design(hkl: np.ndarray) -> np.ndarray:
        h, k, l = (hkl[:, j].astype(np.float64) for j in range(3))  # noqa: E741
        return np.stack([h * h, k * k, l * l, h * k, h * l, k * l], 1)  # [n, 6]

    @staticmethod
    def reciprocal_metric(parameters: np.ndarray) -> np.ndarray:
        p = parameters
        return np.array(
            [[p[0], 0.5 * p[3], 0.5 * p[4]], [0.5 * p[3], p[1], 0.5 * p[5]], [0.5 * p[4], 0.5 * p[5], p[2]]]
        )

    @staticmethod
    def cell(reciprocal_metric: np.ndarray) -> np.ndarray | None:
        """The cell of G*, or None when G* is singular or not a metric."""
        try:
            cell = cell_from_metric(np.linalg.inv(reciprocal_metric))
        except np.linalg.LinAlgError:
            return None
        return cell if cell is not None and np.all(np.isfinite(cell)) else None

    @staticmethod
    def two_theta(hkl: np.ndarray, cell: np.ndarray) -> np.ndarray:
        q = quadratic_form(hkl, np.linalg.inv(metric_from_cell(cell))).clip(1e-12)
        return two_theta_from_q(q)

    @staticmethod
    def solve(
        design: np.ndarray, target: np.ndarray, weights: np.ndarray, constraint: np.ndarray
    ) -> tuple[np.ndarray | None, float]:
        """(p, weighted residual sum of squares) of the constrained fit."""
        root = np.sqrt(weights)[:, None]
        try:
            reduced, *_ = np.linalg.lstsq((design @ constraint) * root, target * root[:, 0], rcond=1e-10)
        except np.linalg.LinAlgError:
            return None, np.inf
        parameters = constraint @ reduced
        return parameters, float(np.sum(weights * (design @ parameters - target) ** 2))

    @classmethod
    def intensity_weighted_fit(
        cls, hkl: np.ndarray, two_theta: np.ndarray, intensity: np.ndarray
    ) -> tuple[np.ndarray | None, dict]:
        """The cell fitted to a labelled list, weights sqrt(I)."""
        return cls.fit(hkl, two_theta, weights=np.sqrt(np.clip(intensity, 1e-6, None)))

    @classmethod
    def fit(
        cls,
        hkl: np.ndarray,
        two_theta: np.ndarray,
        weights: np.ndarray | None = None,
        robust_rounds: int = ROBUST_ROUNDS,
        system: str | None = None,
    ) -> tuple[np.ndarray | None, dict]:
        """(cell, info); the cell is None when no crystal system gives a realisable cell, as for an inconsistent list.
        `system` fixes the crystal system."""
        hkl, two_theta = np.asarray(hkl), np.asarray(two_theta, dtype=np.float64)
        inside = (two_theta > TWO_THETA_MIN - WINDOW_MARGIN) & (two_theta < TWO_THETA_MAX + WINDOW_MARGIN)
        used = inside & np.any(hkl != 0, axis=1)
        hkl, two_theta = hkl[used], two_theta[used]
        count = len(hkl)
        if count < 2:
            return None, {"n_used": count, "reason": "too few reflections"}
        design = cls.design(hkl)
        target = (2.0 * np.sin(np.radians(0.5 * two_theta)) / CU_K_ALPHA) ** 2  # 1/d^2
        weights = np.ones_like(target) if weights is None else np.asarray(weights, np.float64)[used]
        for _ in range(max(1, robust_rounds)):
            parameters, _ = cls.solve(design, target, weights, np.eye(6))
            if parameters is None:
                break
            residuals = design @ parameters - target
            scale = MAD_TO_SIGMA * np.median(np.abs(residuals - np.median(residuals))) + 1e-12
            weights = 1.0 / (1.0 + (np.abs(residuals) / (2.0 * scale)) ** 2)
        best = None
        total_weight = float(np.sum(weights))
        for name, constraint in CRYSTAL_SYSTEMS.items():
            free = constraint.shape[1]
            if (system is not None and name != system) or count < free + 1:
                continue
            parameters, residual = cls.solve(design, target, weights, constraint)
            cell = None if parameters is None else cls.cell(cls.reciprocal_metric(parameters))
            if cell is None:
                continue
            # BIC = n ln(RSS / n) + k ln n, with the total robust weight as n
            bic = total_weight * math.log(max(residual / max(total_weight, 1e-12), 1e-30))
            bic += free * math.log(max(total_weight, 2.0))
            if best is None or bic < best[0]:
                best = (bic, name, cell, residual, free)
        if best is None:
            return None, {"n_used": count, "reason": "no metric model fits"}
        bic, name, cell, residual, free = best
        rms = float(math.sqrt(residual / max(total_weight, 1e-12)))
        two_theta_rms = float(np.sqrt(np.mean((two_theta - cls.two_theta(hkl, cell)) ** 2)))
        info = {"n_used": count, "system": name, "n_par": free, "bic": bic, "rms_invd2": rms, "tt_rms": two_theta_rms}
        return cell, dict(info, reason=None)
