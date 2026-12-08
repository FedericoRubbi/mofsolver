# relabelling_start.py
"""The start of the re-labelling of a Reflection Transformer list by the Indexing MDLM: the labels consistent with the
fitted cell, in canonical form, are kept and the others masked, to be resampled."""

from typing import NamedTuple

import numpy as np

from mofsolver.core.lattice.holohedry import Holohedry
from mofsolver.core.lattice.niggli_reduction import niggli_reduction
from mofsolver.core.representation.reflections.fitted_list import FittedList
from mofsolver.core.representation.reflections.label_classes import MASK, MAX_INDEX

INTEGRALITY_TOLERANCE = 1e-6


class RelabellingStart(NamedTuple):
    two_theta: np.ndarray  # [n], the list's peaks in 2theta order
    intensity: np.ndarray  # [n]
    labels: np.ndarray  # [n, 3] classes, MASK where resampled

    @classmethod
    def of(cls, job: tuple[np.ndarray, np.ndarray, np.ndarray, float, int]) -> "RelabellingStart | None":
        """(hkl, 2theta, I, extra masking rate, seed) -> the initial labels; every label masked when the fitted cell is
        implausible or has no reduced setting, a further random fraction masked when asked; None below three peaks."""
        hkl, two_theta, intensity, extra_masking, seed = job
        fitted = FittedList.of(hkl, two_theta, intensity)
        if fitted is None:
            return None
        all_masked = cls(fitted.two_theta, fitted.intensity, np.full((len(fitted.hkl), 3), MASK, np.int64))
        if fitted.cell is None:
            return all_masked
        kept = fitted.consistent
        try:
            setting = fitted.setting()
            reduced_metric, labels = setting.metric, fitted.hkl @ setting.transform.T  # [n, 3] float
            kept = kept & (np.abs(labels - np.rint(labels)).max(1) < INTEGRALITY_TOLERANCE)
            labels = np.rint(labels).astype(np.int64)
        except ValueError:
            try:
                reduced_metric, change = niggli_reduction(fitted.metric)
            except ValueError:  # a numerically degenerate fitted cell: the MDLM labels the whole list
                return all_masked
            labels = fitted.hkl @ change.T
        canonical = Holohedry(reduced_metric).canonical(labels)
        kept = kept & (np.abs(canonical) <= MAX_INDEX).all(1) & (np.abs(fitted.hkl).sum(1) > 0)
        kept = kept & (np.random.default_rng(seed).random(len(kept)) >= extra_masking)
        classes = np.where(kept[:, None], np.clip(canonical, -MAX_INDEX, MAX_INDEX) + MAX_INDEX, MASK)
        return cls(fitted.two_theta, fitted.intensity, classes.astype(np.int64))
