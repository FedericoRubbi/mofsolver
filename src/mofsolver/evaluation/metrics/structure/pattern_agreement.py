# pattern_agreement.py
"""Agreement of a structure with a stored pattern (thesis, Section 'Agreement with the Pattern')."""

from collections.abc import Sequence

import numpy as np
import torch

from mofsolver.core.diffraction.powder_pattern import PowderPattern
from mofsolver.core.diffraction.profile_similarity import normalise


def pattern_agreement(
    atomic_numbers: Sequence[int], lattice: np.ndarray, fractional: np.ndarray, stored_intensity: np.ndarray
) -> tuple[float, float]:
    """(cos, Rwp) between the simulated and the normalised stored profile; with the least-squares scale
    Rwp = sqrt(1 - cos^2). Runs on one CPU thread (the evaluation programs parallelise over processes)."""
    assert (
        np.shape(lattice) == (3, 3)
        and np.shape(fractional) == (len(atomic_numbers), 3)
        and np.ndim(stored_intensity) == 1
    )
    torch.set_num_threads(1)
    simulated = (
        PowderPattern(atomic_numbers, lattice).profile(torch.as_tensor(np.asarray(fractional, float) % 1.0)).numpy()
    )
    stored = normalise(stored_intensity)  # [G]
    cosine = float(stored @ simulated / (np.linalg.norm(stored) * np.linalg.norm(simulated)))
    return cosine, float(np.sqrt(max(1.0 - cosine * cosine, 0.0)))
