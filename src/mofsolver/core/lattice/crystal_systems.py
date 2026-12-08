# crystal_systems.py
"""Constraints of the crystal systems on p = (G*11, G*22, G*33, 2 G*12, 2 G*13, 2 G*23): p = C q with q the free
parameters. Entry i of a system is (coefficient, free parameter) of p_i; hexagonal has 2 G*12 = G*11 (gamma = 120
degrees)."""

import numpy as np


def constraint(entries: list[tuple[int, int]]) -> np.ndarray:
    """C [6, number of free parameters]."""
    matrix = np.zeros((6, max(free for _, free in entries) + 1), dtype=np.float64)
    for row, (coefficient, free) in enumerate(entries):
        matrix[row, free] = coefficient
    return matrix


CRYSTAL_SYSTEMS = {
    "triclinic": np.eye(6),
    "monoclinic_b": constraint([(1, 0), (1, 1), (1, 2), (0, 3), (1, 3), (0, 3)]),
    "monoclinic_c": constraint([(1, 0), (1, 1), (1, 2), (1, 3), (0, 3), (0, 3)]),
    "monoclinic_a": constraint([(1, 0), (1, 1), (1, 2), (0, 3), (0, 3), (1, 3)]),
    "orthorhombic": constraint([(1, 0), (1, 1), (1, 2), (0, 2), (0, 2), (0, 2)]),
    "tetragonal_c": constraint([(1, 0), (1, 0), (1, 1), (0, 1), (0, 1), (0, 1)]),
    "tetragonal_a": constraint([(1, 0), (1, 1), (1, 1), (0, 1), (0, 1), (0, 1)]),
    "hexagonal": constraint([(1, 0), (1, 0), (1, 1), (1, 0), (0, 1), (0, 1)]),
    "rhombohedral": constraint([(1, 0), (1, 0), (1, 0), (1, 1), (1, 1), (1, 1)]),
    "cubic": constraint([(1, 0), (1, 0), (1, 0), (0, 0), (0, 0), (0, 0)]),
}
