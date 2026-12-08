# cell_seed.py
"""The start of the proposals around the cell fitted to one Reflection Transformer list."""

from typing import NamedTuple

import numpy as np

from mofsolver.core.lattice.niggli_reduction import niggli_reduction
from mofsolver.core.representation.reflections.fitted_list import FittedList


class CellSeed(NamedTuple):
    two_theta: np.ndarray  # [n], the list's peaks in 2theta order
    intensity: np.ndarray  # [n]
    reciprocal_metric: np.ndarray  # [3, 3] G* of the fitted cell, in the list's basis
    reduced_metric: np.ndarray  # [3, 3] G of its canonical setting (Niggli, or itself, when none is found)

    @classmethod
    def of(cls, decoded: tuple[np.ndarray, np.ndarray, np.ndarray]) -> "CellSeed | None":
        """The seed of one decoded list (hkl, 2theta, I), None when the list has no plausible fitted cell."""
        fitted = FittedList.of(*decoded)
        if fitted is None or fitted.cell is None:
            return None
        metric = fitted.metric
        try:
            reduced = fitted.setting().metric
        except ValueError:
            try:
                reduced = niggli_reduction(metric)[0]
            except ValueError:
                reduced = metric
        return cls(fitted.two_theta, fitted.intensity, np.linalg.inv(metric), reduced)
