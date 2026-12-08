# soft_refinement.py
"""Soft refinement of a candidate cell (thesis, Section 'Refinement and Selection'): every peak is attracted to all
lines."""

import numpy as np
from scipy.optimize import minimize

from mofsolver.core.crystal.cell_metric import metric_from_vector, metric_to_vector
from mofsolver.core.diffraction.bragg_geometry import q_from_two_theta
from mofsolver.core.lattice.line_list import allowed_lines
from mofsolver.core.lattice.metric_fit import design_matrix

from .hard_refinement import LINES_BEYOND_LAST_PEAK, MAX_TWO_THETA, MIN_INTENSITY, HardRefinement
from .refined_cell import RefinedCell

SIGMAS = (0.40, 0.25, 0.15, 0.10, 0.06, 0.03)  # degrees
LINE_MARGIN = 1.05
REFERENCE_STEP = 0.01  # degrees


class SoftRefinement:
    """For each width sigma (annealed), maximise sum_i w_i log((1/M) sum_j exp(-(Q_i - Q_j(p))^2 / 2 s_i^2)) over the
    six entries p of G* (L-BFGS-B), where s_i is sigma expressed in Q at peak i and w_i is proportional to sqrt(I_i)."""

    def __init__(self, sigmas: tuple[float, ...] = SIGMAS, max_iterations: int = 60) -> None:
        self.sigmas, self.max_iterations = sigmas, max_iterations

    def refine(self, two_theta: np.ndarray, intensity: np.ndarray, reciprocal_metric: np.ndarray) -> np.ndarray | None:
        """The refined G* [3, 3], or None when the lines cannot be enumerated or the metric stops being positive
        definite."""
        two_theta = np.asarray(two_theta, np.float64)
        assert np.shape(intensity) == two_theta.shape and np.shape(reciprocal_metric) == (3, 3)
        q = q_from_two_theta(two_theta)  # [n]
        weights = np.sqrt(np.clip(np.asarray(intensity, np.float64), MIN_INTENSITY, None))
        weights = weights / weights.sum()  # [n]
        q_max = q_from_two_theta(min(two_theta.max() + LINES_BEYOND_LAST_PEAK, MAX_TWO_THETA))
        q_per_step = q_from_two_theta(two_theta + REFERENCE_STEP) - q  # [n] Q per 0.01 degrees at each peak
        parameters = metric_to_vector(np.asarray(reciprocal_metric, np.float64))  # [6]
        scale = np.abs(parameters[:3]).mean()
        for sigma in self.sigmas:
            lines, _ = allowed_lines(metric_from_vector(parameters), q_max * LINE_MARGIN)
            if lines is None or len(lines) < 2:
                return None
            design = design_matrix(lines)  # [M, 6], Q_j = A_j . p
            widths = q_per_step * (sigma / REFERENCE_STEP)  # [n]

            def objective(
                x: np.ndarray, design: np.ndarray = design, widths: np.ndarray = widths
            ) -> tuple[float, np.ndarray]:
                q_lines = design @ (x * scale)  # [M]
                distance = (q[:, None] - q_lines[None, :]) / widths[:, None]  # [n, M]
                log_kernel = -0.5 * distance * distance
                peak = log_kernel.max(1, keepdims=True)  # [n, 1]
                kernel = np.exp(log_kernel - peak)  # [n, M]
                total = kernel.sum(1)  # [n]
                value = -(weights * (np.log(total / len(design) + 1e-300) + peak[:, 0])).sum()
                responsibility = kernel / total[:, None]  # [n, M]
                gradient_q = (weights[:, None] * responsibility * (-distance / widths[:, None])).sum(0)  # [M]
                return value, (gradient_q @ design) * scale  # [6]

            result = minimize(
                objective, parameters / scale, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iterations}
            )
            proposal = result.x * scale
            if not np.all(np.linalg.eigvalsh(metric_from_vector(proposal)) > 0):
                return None
            parameters = proposal
        return metric_from_vector(parameters)

    def refine_then_index(
        self, two_theta: np.ndarray, intensity: np.ndarray, reciprocal_metric: np.ndarray
    ) -> RefinedCell:
        """Soft refinement, then the hard refinement from its result (labels and figure of merit)."""
        metric = self.refine(two_theta, intensity, reciprocal_metric)
        return RefinedCell.failed() if metric is None else HardRefinement().refine(two_theta, intensity, metric)
