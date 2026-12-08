# figure_of_merit.py
"""de Wolff's figure of merit of an indexing (thesis, Section 'Refinement and Selection')."""

import numpy as np

from mofsolver.core.diffraction.bragg_geometry import q_from_two_theta, two_theta_from_q

WINDOW = 0.05  # degrees


def figure_of_merit(
    q_observed: np.ndarray,
    q_assigned: np.ndarray,
    indexed: np.ndarray,
    q_lines: np.ndarray,
    n: int | None = None,
    window: float = WINDOW,
) -> float:
    """M = Q_n / (2 <|dQ|> N_calc) over the first n observed peaks (all when None): <|dQ|> is the mean distance to the
    assigned line (the width of the window in Q for a peak left unindexed), N_calc the number of distinct lines up to
    Q_n."""
    assert q_observed.shape == q_assigned.shape == indexed.shape
    order = np.argsort(q_observed)
    if n is not None:
        order = order[:n]
    observed, assigned, within = q_observed[order], q_assigned[order], indexed[order]
    q_n = observed.max()
    penalty = q_from_two_theta(two_theta_from_q(observed) + window) - observed  # [n]
    mean_error = np.where(within, np.abs(observed - assigned), penalty).mean()
    below = q_lines[q_lines <= q_n * (1 + 1e-6)]
    n_lines = len(np.unique(np.round(below / max(q_n, 1e-12), 7))) if len(below) else 0
    return float(q_n / (2.0 * max(mean_error, 1e-12) * max(n_lines, 1)))
