# ligand_translation.py
"""Integer translation t of an unwrapped ligand (the gauge of its periodic image). 'centroid': the unwrapped centroid in
[0, 1)^3. 'minimax': among t_centroid + {-1, 0, 1}^3, the t minimising the largest |component| of the ligand's
attachment shifts (metal -> ligand), ties broken by the distance to t_centroid, then lexicographically."""

import itertools

import numpy as np

GAUGES = ("minimax", "centroid")
NEIGHBOURS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), np.int64)  # [27, 3]


def attachment_shifts(edges: list, membership: np.ndarray, images: np.ndarray, ligand: int) -> list[np.ndarray]:
    """sigma(t) + t of every bond between the ligand and another atom, oriented towards the ligand atom."""
    shifts = []
    for i, j, shift in edges:
        inside_i, inside_j = membership[i] == ligand, membership[j] == ligand
        if inside_j and not inside_i:
            shifts.append(np.asarray(shift) - images[j])
        elif inside_i and not inside_j:
            shifts.append(-np.asarray(shift) - images[i])
    return shifts


def ligand_translation(
    fractional: np.ndarray,
    images: np.ndarray,
    atoms: np.ndarray,
    edges: list,
    membership: np.ndarray,
    ligand: int,
    gauge: str = "minimax",
) -> np.ndarray:
    """t [3] of the ligand `ligand` made of `atoms` (fractional [N, 3] wrapped, images [N, 3] unwrapping offsets)."""
    assert gauge in GAUGES and fractional.shape == images.shape
    centroid = -np.floor((fractional[atoms] + images[atoms]).mean(0)).astype(np.int64)
    shifts = attachment_shifts(edges, membership, images, ligand) if gauge == "minimax" else []
    if not shifts:
        return centroid
    stacked = np.stack(shifts)  # [A, 3]
    best = None
    for step in NEIGHBOURS:
        translation = centroid + step
        key = (int(np.abs(stacked - translation).max()), int(np.abs(step).sum()), tuple(step))
        if best is None or key < best[0]:
            best = (key, translation)
    return best[1]
