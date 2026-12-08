# fitted_list.py
"""A decoded Reflection Transformer list as the editors read it, with the cell fitted to it."""

from typing import NamedTuple

import numpy as np

from mofsolver.core.crystal.cell_metric import is_plausible_cell, metric_from_cell
from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN, quadratic_form, two_theta_from_q
from mofsolver.core.lattice.canonical_setting import CanonicalSetting
from mofsolver.core.lattice.indexing.figure_of_merit import WINDOW
from mofsolver.core.lattice.indexing.list_cell_fit import ListCellFit

from .reflection_tokens import MAX_REFLECTIONS

MIN_PEAKS = 3


class FittedList(NamedTuple):
    hkl: np.ndarray  # [n, 3]
    two_theta: np.ndarray  # [n]
    intensity: np.ndarray  # [n]
    cell: np.ndarray | None  # [6], None when the fitted cell is implausible
    consistent: np.ndarray | None  # [n] bool, peaks the fitted cell places within WINDOW

    @classmethod
    def of(cls, hkl: np.ndarray, two_theta: np.ndarray, intensity: np.ndarray) -> "FittedList | None":
        """The peaks inside the window ordered by 2theta (ties by decreasing intensity), at most MAX_REFLECTIONS, and
        the cell of ListCellFit.intensity_weighted_fit; None below MIN_PEAKS peaks."""
        assert hkl.shape == (len(two_theta), 3) and intensity.shape == two_theta.shape
        order = np.lexsort((-intensity, two_theta))
        order = order[(two_theta[order] > TWO_THETA_MIN) & (two_theta[order] < TWO_THETA_MAX)][:MAX_REFLECTIONS]
        hkl, two_theta, intensity = hkl[order], two_theta[order], intensity[order]
        if len(two_theta) < MIN_PEAKS:
            return None
        cell, _ = ListCellFit.intensity_weighted_fit(hkl, two_theta, intensity)
        if not is_plausible_cell(cell):
            return cls(hkl, two_theta, intensity, None, None)
        predicted = two_theta_from_q(quadratic_form(hkl, np.linalg.inv(metric_from_cell(cell))))
        return cls(hkl, two_theta, intensity, cell, np.abs(predicted - two_theta) <= WINDOW)

    @property
    def metric(self) -> np.ndarray:
        return metric_from_cell(self.cell)

    def setting(self) -> CanonicalSetting:
        """Canonical setting of the fitted cell from the consistent peaks, or from all when fewer than MIN_PEAKS are
        consistent. ValueError when there is none."""
        labels = self.hkl[self.consistent] if self.consistent.sum() >= MIN_PEAKS else self.hkl
        return CanonicalSetting.of(labels, self.cell)
