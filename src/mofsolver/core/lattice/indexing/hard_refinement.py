# hard_refinement.py
"""Hard refinement of a candidate cell against the observed peaks (thesis, Section 'Refinement and Selection')."""

import numpy as np

from mofsolver.core.crystal.cell_metric import metric_to_vector
from mofsolver.core.diffraction.bragg_geometry import q_from_two_theta, two_theta_from_q
from mofsolver.core.lattice.line_list import allowed_lines
from mofsolver.core.lattice.metric_fit import fit_reciprocal_metric

from .figure_of_merit import WINDOW, figure_of_merit
from .refined_cell import RefinedCell

# (number of lowest-angle peaks used, assignment window in degrees). Low-angle lines are sparse and correctly assigned
# for cells with errors of 1-2 %; high-angle lines enter once the cell is accurate. 0 means all peaks.
SCHEDULE = (
    (8, 0.25),
    (8, 0.2),
    (10, 0.2),
    (12, 0.15),
    (14, 0.15),
    (16, 0.12),
    (20, 0.1),
    (24, 0.1),
    (28, 0.08),
    (32, 0.08),
    (40, 0.07),
    (48, 0.06),
    (64, 0.05),
    (0, 0.05),
    (0, 0.05),
)
MIN_ASSIGNED, MIN_ASSIGNED_UNRESTRAINED = 3, 12
LINES_BEYOND_LAST_PEAK, MAX_TWO_THETA = 1.0, 40.0  # degrees
MIN_INTENSITY = 1e-4


class HardRefinement:
    """Every round assigns each peak to its nearest line when within the window and refits G* by weighted least squares
    (weights sqrt(I)), with a ridge towards the current cell until the final rounds."""

    def __init__(self, schedule: tuple[tuple[int, float], ...] = SCHEDULE) -> None:
        self.schedule = schedule

    def refine(self, two_theta: np.ndarray, intensity: np.ndarray, reciprocal_metric: np.ndarray) -> RefinedCell:
        two_theta = np.asarray(two_theta, np.float64)
        assert np.shape(intensity) == two_theta.shape and np.shape(reciprocal_metric) == (3, 3)
        q_observed = q_from_two_theta(two_theta)  # [n]
        weights = np.sqrt(np.clip(np.asarray(intensity, np.float64), MIN_INTENSITY, None))  # [n]
        q_max = q_from_two_theta(min(two_theta.max() + LINES_BEYOND_LAST_PEAK, MAX_TWO_THETA))
        metric = np.asarray(reciprocal_metric, np.float64)
        order = np.argsort(two_theta)
        lines, q_lines = allowed_lines(metric, q_max)
        if lines is None or len(lines) < 2:
            return RefinedCell.failed()
        for n_used, window in self.schedule:
            used = order if n_used == 0 else order[:n_used]
            if n_used and n_used > len(order) and n_used != self.schedule[0][0]:
                continue
            pick, within = self.assign(two_theta[used], q_lines, window)
            if within.sum() < MIN_ASSIGNED:
                return RefinedCell.failed()
            final = n_used == 0 or n_used >= len(order)
            prior = None if final and within.sum() >= MIN_ASSIGNED_UNRESTRAINED else metric_to_vector(metric)
            metric = fit_reciprocal_metric(
                lines[pick[within]], q_observed[used][within], weights[used][within], prior=prior
            )
            if metric is None:
                return RefinedCell.failed()
            lines, q_lines = allowed_lines(metric, q_max)
            if lines is None or len(lines) < 2:
                return RefinedCell.failed()
        pick, within = self.assign(two_theta, q_lines, WINDOW)
        hkl = np.where(within[:, None], lines[pick], 0)  # [n, 3]
        q_assigned = q_lines[pick]  # [n]
        return RefinedCell(
            ok=True,
            reciprocal_metric=metric,
            hkl=hkl,
            indexed=within,
            fraction_indexed=float(within.mean()),
            figure_of_merit=figure_of_merit(q_observed, q_assigned, within, q_lines),
            figure_of_merit_20=figure_of_merit(q_observed, q_assigned, within, q_lines, n=20),
        )

    @staticmethod
    def assign(two_theta: np.ndarray, q_lines: np.ndarray, window: float) -> tuple[np.ndarray, np.ndarray]:
        """(nearest line of every peak, whether it lies within the window)."""
        line_positions = two_theta_from_q(q_lines)  # [M], increasing
        right = np.clip(np.searchsorted(line_positions, two_theta), 1, len(line_positions) - 1)  # [n]
        left_position, right_position = line_positions[right - 1], line_positions[right]
        pick = np.where(np.abs(two_theta - left_position) <= np.abs(right_position - two_theta), right - 1, right)
        return pick, np.abs(line_positions[pick] - two_theta) <= window
