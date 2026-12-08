# metric_fit.py
"""Weighted least-squares fit of the six entries of G* to indexed peaks, Q_obs = h^T G* h."""

import numpy as np

from mofsolver.core.crystal.cell_metric import metric_from_vector

ROBUST_ROUNDS = 3
MAD_TO_SIGMA = 1.4826


def design_matrix(hkl: np.ndarray) -> np.ndarray:
    """Rows (h^2, k^2, l^2, 2hk, 2hl, 2kl), so that Q = A p with p = (G*11, G*22, G*33, G*12, G*13, G*23)."""
    h = hkl.astype(np.float64)
    assert h.shape[1:] == (3,)
    return np.stack(
        [h[:, 0] ** 2, h[:, 1] ** 2, h[:, 2] ** 2, 2 * h[:, 0] * h[:, 1], 2 * h[:, 0] * h[:, 2], 2 * h[:, 1] * h[:, 2]],
        1,
    )  # [n, 6]


def fit_reciprocal_metric(
    hkl: np.ndarray, q: np.ndarray, weights: np.ndarray, prior: np.ndarray | None = None, ridge: float = 1e-3
) -> np.ndarray | None:
    """G* [3, 3] minimising sum w (A p - Q)^2, reweighted twice by w / (1 + (r / 2 s)^2) with s the robust (MAD) scale
    of the residuals r; None when the result is not positive definite. A ridge towards `prior` (relative to its
    magnitude) stabilises poorly constrained directions in early rounds, which include few peaks."""
    design = design_matrix(hkl)  # [n, 6]
    assert q.shape == weights.shape == (len(design),)
    if prior is not None:
        scale = np.full(6, np.abs(prior[:3]).mean())
        penalty = np.diag(1.0 / scale) * np.sqrt(ridge * max(len(q), 1)) * np.median(np.abs(q))  # [6, 6]
    for round_ in range(ROBUST_ROUNDS):
        root = np.sqrt(weights)
        system, target = design * root[:, None], q * root
        if prior is not None:
            system, target = np.vstack([system, penalty]), np.concatenate([target, penalty @ prior])
        parameters, *_ = np.linalg.lstsq(system, target, rcond=None)  # [6]
        residuals = design @ parameters - q  # [n]
        if round_ < ROBUST_ROUNDS - 1:
            sigma = MAD_TO_SIGMA * np.median(np.abs(residuals - np.median(residuals))) + 1e-12
            weights = weights / (1.0 + (np.abs(residuals) / (2.0 * sigma)) ** 2)
    fitted = metric_from_vector(parameters)
    return fitted if np.all(np.linalg.eigvalsh(fitted) > 0) else None
