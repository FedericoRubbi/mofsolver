# canonical_index.py
"""Canonical labels of the observable reflections (thesis, Appendix 'Lattice DDPM and Indexing MDLM'): Miller indices
in the Niggli-reduced primitive cell, each replaced by the representative of its orbit under the holohedry."""

from typing import ClassVar

import numpy as np

from mofsolver.core.crystal.cell_metric import VECTOR_COLUMNS, VECTOR_ROWS, metric_from_vector
from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN
from mofsolver.core.lattice.canonical_setting import CanonicalSetting
from mofsolver.core.lattice.holohedry import Holohedry

from .reflection_bins import MIN_INTENSITY

STORED_REFLECTIONS = 160
UNIT_METRICS = np.array([metric_from_vector(unit) for unit in np.eye(6)])  # [6, 3, 3], E_c of entry c of G


class CanonicalIndex:
    """One entry per structure of the sticks (stick/<dataset>_<split>.npz, or its packed form with offsets), set as a
    class attribute so that forked workers share it."""

    sticks: ClassVar[dict] = {}

    @staticmethod
    def symmetric_projection(operations: np.ndarray) -> np.ndarray:
        """[6, 6] average over the operations S of the linear map G -> S G S^T on the six entries of G: it projects a
        change of the metric on the metrics the holohedry preserves."""
        assert operations.shape[1:] == (3, 3)
        images = np.einsum("oij,cjk,olk->ocil", operations, UNIT_METRICS, operations)  # S E_c S^T  [|ops|, 6, 3, 3]
        return images[:, :, VECTOR_ROWS, VECTOR_COLUMNS].sum(0).T / len(operations)

    @classmethod
    def entry(cls, index: int) -> tuple[int, dict | None, str | None]:
        """(index, entry, None), or (index, None, error) when the reflections give no canonical setting. The entry holds
        at most STORED_REFLECTIONS observable reflections ordered by 2theta (ties by decreasing intensity)."""
        sticks, count = cls.sticks, int(cls.sticks["st_n"][index])
        if "off" in sticks:
            span = slice(int(sticks["off"][index]), int(sticks["off"][index]) + count)
            positions, intensities, hkl = sticks["st_p"][span], sticks["st_v"][span], sticks["st_h"][span]
        else:
            positions, intensities, hkl = (sticks[key][index, :count] for key in ("st_p", "st_v", "st_h"))
        try:
            setting = CanonicalSetting.of(hkl.astype(np.int64), sticks["lattice"][index].astype(np.float64))
            holohedry = Holohedry(setting.metric)
        except ValueError as error:
            return index, None, repr(error)
        observable = (intensities > MIN_INTENSITY) & (positions > TWO_THETA_MIN) & (positions < TWO_THETA_MAX)
        live = np.nonzero(observable)[0]
        order = live[np.lexsort((-intensities[live], positions[live]))][:STORED_REFLECTIONS]
        operations = holohedry.operations
        entry = {
            "n": len(order),
            "hkl": holohedry.canonical(setting.hkl[order]),
            "tt": positions[order],
            "I": intensities[order],
            "G": setting.metric,
            "proj": cls.symmetric_projection(operations),
            "n_c": setting.centring,
            "n_ops": len(operations),
            "T": setting.transform,
        }
        return index, entry, None
