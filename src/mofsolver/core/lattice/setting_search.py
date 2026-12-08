# setting_search.py
"""Integer change of basis between two lattices from their metrics alone (thesis, Section 'Lattice')."""

import itertools
from collections.abc import Collection

import numpy as np

from mofsolver.core.diffraction.bragg_geometry import quadratic_form

SEARCH_RADIUS = 6
VECTORS = np.array(
    [v for v in itertools.product(range(-SEARCH_RADIUS, SEARCH_RADIUS + 1), repeat=3) if any(v)], dtype=np.int64
)


def find_setting(
    reference: np.ndarray,
    fitted: np.ndarray,
    eps: float = 0.01,
    dets: Collection[int] | None = None,
    max_cand: int = 400,
) -> tuple[np.ndarray | None, float | None]:
    """(T, deviation) with integer T such that T^T G*_ref T ~ G*_f (labels h_ref = T h_f), or (None, None).

    The columns of T are reference reciprocal-lattice vectors whose Gram matrix matches the fitted one: diagonal entries
    within `eps` relative, off-diagonal ones within eps sqrt(G*_ii G*_jj). `dets` restricts |det T| (1: the reference
    lattice in another basis; n_c: its primitive lattice). Only the two metrics are used, never the predicted labels, so
    that an incorrect indexing is not accepted through a relabelling. The closest admissible T is returned with its
    largest relative deviation.
    """
    assert reference.shape == fitted.shape == (3, 3)
    lengths = quadratic_form(VECTORS, reference)  # [V]
    columns = []
    for j in range(3):
        target = fitted[j, j]
        index = np.nonzero(np.abs(lengths - target) <= eps * target)[0]
        if len(index) == 0:
            return None, None
        if len(index) > max_cand:
            index = index[np.argsort(np.abs(lengths[index] - target))[:max_cand]]
        columns.append(VECTORS[index])  # [n_j, 3]
    scale = np.sqrt(np.diag(fitted))  # [3]
    projected = columns[0] @ reference  # [n0, 3]
    products01 = projected @ columns[1].T  # [n0, n1]
    first, second = np.nonzero(np.abs(products01 - fitted[0, 1]) <= eps * scale[0] * scale[1])
    if len(first) == 0:
        return None, None
    products02 = projected[first] @ columns[2].T  # [m, n2]
    products12 = (columns[1][second] @ reference) @ columns[2].T  # [m, n2]
    within = (np.abs(products02 - fitted[0, 2]) <= eps * scale[0] * scale[2]) & (
        np.abs(products12 - fitted[1, 2]) <= eps * scale[1] * scale[2]
    )
    pair, third = np.nonzero(within)
    if len(pair) == 0:
        return None, None
    settings = np.stack(
        [columns[0][first[pair]], columns[1][second[pair]], columns[2][third]], axis=2
    )  # [s, 3, 3] columns
    determinants = np.abs(np.rint(np.linalg.det(settings.astype(np.float64)))).astype(np.int64)  # [s]
    keep = determinants > 0 if dets is None else np.isin(determinants, list(dets))
    if not keep.any():
        return None, None
    settings = settings[keep]
    gram = np.einsum("nji,jk,nkl->nil", settings, reference, settings)  # [s, 3, 3]
    deviation = np.abs(gram - fitted[None]) / (scale[:, None] * scale[None, :])[None]  # [s, 3, 3]
    worst = deviation.reshape(len(settings), -1).max(1)  # [s]
    best = int(worst.argmin())
    return settings[best], float(worst[best])
