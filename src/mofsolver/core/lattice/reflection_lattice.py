# reflection_lattice.py
"""Integer basis of the lattice spanned by the Miller indices of the observed reflections."""

import numpy as np


def reflection_lattice_basis(hkl: np.ndarray) -> np.ndarray | None:
    """Upper-triangular integer basis [3, 3] (rows) of the lattice spanned by the rows of hkl [n, 3], by Euclid's
    algorithm on each column; None when the rows do not span three dimensions. Centring removes whole sublattices of
    reflections, so that |det| of the basis is the centring index of the cell."""
    assert np.shape(hkl)[1:] == (3,)
    rows = [list(map(int, r)) for r in np.unique(np.asarray(hkl, np.int64), axis=0) if any(r)]
    basis = []
    for column in range(3):
        while True:
            nonzero = [r for r in rows if r[column] != 0]
            if not nonzero:
                break
            pivot = min(nonzero, key=lambda r: abs(r[column]))
            rest = []
            for r in rows:
                if r is pivot:
                    continue
                if r[column] != 0:
                    quotient = r[column] // pivot[column]
                    r = [x - quotient * y for x, y in zip(r, pivot, strict=True)]
                if any(r):
                    rest.append(r)
            if all(r[column] == 0 for r in rest):
                basis.append(pivot if pivot[column] > 0 else [-x for x in pivot])
                rows = rest
                break
            rows = rest + [pivot]
    return np.array(basis, dtype=np.int64) if len(basis) == 3 else None
