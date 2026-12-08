# niggli_reduction.py
"""Niggli reduction of a metric with pymatgen, as an integer change of basis."""

import numpy as np
from pymatgen.core import Lattice

from mofsolver.core.crystal.cell_metric import cell_from_metric

MAX_EDGE, MIN_EDGE = 1000.0, 0.1  # A
MIN_ANGLE, MAX_ANGLE = 1.0, 179.0  # degrees
UNIMODULAR_TOLERANCE = 1e-3


def niggli_reduction(metric: np.ndarray, tolerance: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """(G_red, P) with P integer unimodular and G_red = P G P^T Niggli-reduced.

    pymatgen terminates the process on degenerate cells (b = 1e9 A, for example), which are refused here (ValueError).
    Only implausible magnitudes are refused: an intermediate primitive cell may have angles below 20 degrees.
    """
    assert metric.shape == (3, 3)
    cell = cell_from_metric(metric)
    if cell is None or not (
        np.all(np.isfinite(cell))
        and np.all(cell[:3] <= MAX_EDGE)
        and np.all(cell[:3] > MIN_EDGE)
        and np.all((cell[3:] > MIN_ANGLE) & (cell[3:] < MAX_ANGLE))
    ):
        raise ValueError(f"implausible cell for Niggli: {cell}")
    lattice = Lattice.from_parameters(*cell)
    reduced = lattice.get_niggli_reduced_lattice(tol=tolerance)
    change = reduced.matrix @ np.linalg.inv(lattice.matrix)  # [3, 3]
    integral = np.rint(change)
    if np.abs(change - integral).max() > UNIMODULAR_TOLERANCE or abs(round(np.linalg.det(integral))) != 1:
        raise ValueError("Niggli transform not unimodular")
    integral = integral.astype(np.int64)
    return integral @ metric @ integral.T, integral
