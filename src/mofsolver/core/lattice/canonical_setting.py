# canonical_setting.py
"""Labels of the reflections in the Niggli-reduced primitive setting of their cell."""

from typing import NamedTuple

import numpy as np

from mofsolver.core.crystal.cell_metric import cell_from_metric, metric_from_cell

from .niggli_reduction import niggli_reduction
from .reflection_lattice import reflection_lattice_basis

INTEGRALITY_TOLERANCE = 1e-6


class CanonicalSetting(NamedTuple):
    transform: np.ndarray  # [3, 3] T (exact rationals), h_red = T h
    centring: int  # n_c = 1, 2 (A, B, C, I), 3 (R in hexagonal axes) or 4 (F)
    metric: np.ndarray  # [3, 3] G_red
    reciprocal_metric: np.ndarray  # [3, 3] G*_red
    cell: np.ndarray  # [6] cell of G_red
    hkl: np.ndarray  # [n, 3] int, the reduced labels

    @classmethod
    def of(cls, hkl: np.ndarray, cell: np.ndarray) -> "CanonicalSetting":
        """The primitive reciprocal lattice is spanned by the observed reflections (centring removes whole sublattices);
        its basis rows B give h_p = B^-T h and G*_p = B G* B^T. Niggli reduction of the primitive cell gives P, and the
        labels become h_red = T h with T = P B^-T. ValueError when the reflections do not span 3D or T h is not
        integral."""
        hkl = np.asarray(hkl, np.int64)
        basis = reflection_lattice_basis(hkl)
        if basis is None:
            raise ValueError("reflections do not span 3D")
        centring = int(round(abs(np.linalg.det(basis))))
        primitive_reciprocal = basis @ np.linalg.inv(metric_from_cell(cell)) @ basis.T  # [3, 3]
        reduced, change = niggli_reduction(np.linalg.inv(primitive_reciprocal))
        transform = change @ np.linalg.inv(basis.T)  # [3, 3]
        labels = hkl @ transform.T  # [n, 3]
        integral = np.rint(labels)
        if np.abs(labels - integral).max() > INTEGRALITY_TOLERANCE:
            raise ValueError("non-integer reduced labels")
        return cls(
            transform, centring, reduced, np.linalg.inv(reduced), cell_from_metric(reduced), integral.astype(np.int64)
        )
