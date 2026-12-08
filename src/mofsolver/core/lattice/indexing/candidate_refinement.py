# candidate_refinement.py
"""Refinement of a candidate cell as the lattice stage applies it: the best of the hard and two soft refinements."""

import os

import numpy as np

from .hard_refinement import HardRefinement
from .refined_cell import RefinedCell
from .soft_refinement import SoftRefinement

# 'both' (default): the hard refinement, and soft (0.15 -> 0.03 deg) or (0.10 -> 0.03 deg) then hard; the highest figure
# of merit is kept (label-free). 'hard': the hard refinement only.
REFINEMENT = os.environ.get("MOFSOLVER_REFINE", "both")
SOFT_SCHEDULES = ((0.15, 0.10, 0.06, 0.03), (0.10, 0.06, 0.04, 0.03))


class CandidateRefinement:
    @staticmethod
    def refine(two_theta: np.ndarray, intensity: np.ndarray, reciprocal_metric: np.ndarray) -> RefinedCell:
        hard = HardRefinement()
        if REFINEMENT == "hard":
            return hard.refine(two_theta, intensity, reciprocal_metric)
        results = [hard.refine(two_theta, intensity, reciprocal_metric)]
        for sigmas in SOFT_SCHEDULES:
            try:
                metric = SoftRefinement(sigmas).refine(two_theta, intensity, reciprocal_metric)
            except Exception:  # noqa: BLE001
                metric = None
            if metric is not None:
                results.append(hard.refine(two_theta, intensity, metric))
        refined = [result for result in results if result.ok]
        return max(refined, key=lambda result: result.figure_of_merit) if refined else RefinedCell.failed()
