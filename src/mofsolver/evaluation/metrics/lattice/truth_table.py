# truth_table.py
"""True reflections, cells and primitive lattices of one split, as the lattice criteria compare candidates with them."""

from typing import ClassVar

import numpy as np

from mofsolver import paths
from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN
from mofsolver.core.lattice.reflection_lattice import reflection_lattice_basis
from mofsolver.core.representation.reflections.reflection_bins import MIN_INTENSITY
from mofsolver.core.representation.reflections.reflection_tokens import MAX_REFLECTIONS

from .truth import Truth


class TruthTable:
    """stick/<dataset>_<split>.npz (all reflections) and idx/prim_spglib_<split>.npz (spglib primitive lattices). The
    table of the split being evaluated is activated once per process (`activate`), as the evaluation workers need it."""

    active: ClassVar["TruthTable | None"] = None

    def __init__(self, split: str, dataset: str = paths.DATASET) -> None:
        sticks = np.load(paths.lattice() / f"stick/{dataset}_{split}.npz")
        self.sticks = {key: sticks[key] for key in ("ids", "st_p", "st_v", "st_h", "st_n", "lattice")}
        self.row_of = {str(identity): k for k, identity in enumerate(self.sticks["ids"])}
        primitive_path = paths.lattice() / f"idx/prim_spglib_{split}.npz"
        self.spglib_primitives = {}
        if primitive_path.exists() and dataset == paths.DATASET:
            stored = np.load(primitive_path)
            self.spglib_primitives = dict(zip(map(str, stored["ids"]), stored["C"], strict=True))

    @classmethod
    def activate(cls, split: str, dataset: str = paths.DATASET) -> None:
        cls.active = cls(split, dataset)

    def truth(self, identity: str) -> Truth:
        """The observable reflections (as the Reflection Transformer selects them), the cell and the primitive lattices:
        the one spanned by the reflections and, when available, spglib's, which detects R centring the labels do not
        show."""
        k = self.row_of[identity]
        hkl, two_theta, intensity = self.observable_reflections(
            *(self.sticks[key][k] for key in ("st_p", "st_v", "st_h", "st_n"))
        )
        basis = reflection_lattice_basis(self.sticks["st_h"][k, : int(self.sticks["st_n"][k])])
        primitives = [basis.T.astype(np.int64)]
        if identity in self.spglib_primitives:
            primitives.append(self.spglib_primitives[identity])
        return Truth(hkl, two_theta, intensity, self.sticks["lattice"][k].astype(np.float64), primitives)

    @staticmethod
    def observable_reflections(
        positions: np.ndarray,
        intensities: np.ndarray,
        labels: np.ndarray,
        count: int,
        max_reflections: int = MAX_REFLECTIONS,
        min_intensity: float = MIN_INTENSITY,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(hkl [m, 3], 2theta [m], I [m]) of the reflections inside the window and above the intensity threshold,
        ordered by 2theta then by decreasing intensity, at most max_reflections."""
        k = int(count)
        positions, intensities, labels = positions[:k], intensities[:k], labels[:k].astype(np.int64)
        observable = (positions > TWO_THETA_MIN) & (positions < TWO_THETA_MAX) & (intensities > min_intensity)
        index = np.nonzero(observable)[0]
        index = index[np.lexsort((-intensities[index], positions[index]))][:max_reflections]
        return labels[index], positions[index].astype(np.float64), intensities[index].astype(np.float64)
