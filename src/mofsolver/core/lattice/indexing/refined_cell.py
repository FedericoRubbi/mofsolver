# refined_cell.py
"""Result of refining a candidate cell against the observed peaks."""

from dataclasses import dataclass

import numpy as np


@dataclass
class RefinedCell:
    ok: bool
    reciprocal_metric: np.ndarray | None = None  # [3, 3] G*
    hkl: np.ndarray | None = None  # [n, 3] label of every observed peak, zeros when unindexed
    indexed: np.ndarray | None = None  # [n] bool
    fraction_indexed: float = 0.0
    figure_of_merit: float = 0.0  # M over all peaks
    figure_of_merit_20: float = 0.0  # M over the first 20 peaks

    @classmethod
    def failed(cls) -> "RefinedCell":
        return cls(ok=False)
