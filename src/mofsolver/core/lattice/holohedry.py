# holohedry.py
"""Point group of a lattice and canonical Miller indices under it."""

import itertools

import numpy as np

# the 3480 unimodular matrices with entries in {-1, 0, 1}
_ENTRIES = np.array(list(itertools.product((-1, 0, 1), repeat=9)), dtype=np.int64).reshape(-1, 3, 3)
UNIMODULAR = _ENTRIES[np.abs(np.rint(np.linalg.det(_ENTRIES.astype(np.float64)))) == 1]
KEY_WEIGHTS = (10_000, 100, 1)  # |h| < 50 in practice


class Holohedry:
    """Integer S with S G S^T = G within `tolerance` relative to max(diag G). For a Niggli-reduced basis every lattice
    symmetry has entries in {-1, 0, 1}; the group always contains -identity, so that Friedel mates are merged. A
    tolerance of 1e-3 moves a reflection at 2theta = 30 degrees by about 0.015 degrees, which a powder pattern does not
    resolve."""

    def __init__(self, metric: np.ndarray, tolerance: float = 1e-3) -> None:
        assert metric.shape == (3, 3)
        deviation = np.einsum("nij,jk,nlk->nil", UNIMODULAR, metric, UNIMODULAR) - metric[None]  # [3480, 3, 3]
        within = np.abs(deviation).reshape(len(UNIMODULAR), -1).max(1) <= tolerance * np.abs(np.diag(metric)).max()
        self.operations = UNIMODULAR[within]  # [|ops|, 3, 3]

    def canonical(self, hkl: np.ndarray) -> np.ndarray:
        """The lexicographically largest member of the orbit of every label (h -> S h preserves Q)."""
        hkl = np.asarray(hkl, np.int64)
        assert hkl.shape[1:] == (3,)
        orbits = np.einsum("oij,nj->noi", self.operations, hkl)  # [n, |ops|, 3]
        keys = orbits[..., 0] * KEY_WEIGHTS[0] + orbits[..., 1] * KEY_WEIGHTS[1] + orbits[..., 2]  # [n, |ops|]
        return orbits[np.arange(len(hkl)), keys.argmax(1)]  # [n, 3]
