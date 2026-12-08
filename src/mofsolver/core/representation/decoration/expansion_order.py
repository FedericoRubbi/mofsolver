# expansion_order.py
"""Atom order of an expanded coarse structure: every explicit node is one atom, every block expands to the atoms of
its linker type in canonical order."""

import numpy as np

from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK


def atom_offsets(row: dict, registry: LinkerRegistry) -> list[int]:
    """The index of the first atom of every coarse node."""
    offsets, count = [], 0
    for role, block_id in zip(row["role"], row["block_id"], strict=True):
        offsets.append(count)
        count += len(registry.types[block_id]["z"]) if role == ROLE_BLOCK else 1
    return offsets


def atom_elements(row: dict, registry: LinkerRegistry) -> np.ndarray:
    """[N] the element of every atom in expansion order."""
    elements = []
    for u, role in enumerate(row["role"]):
        elements += list(registry.types[row["block_id"][u]]["z"]) if role == ROLE_BLOCK else [int(row["z"][u])]
    return np.asarray(elements, np.int64)


def node_points(row: dict, positions: np.ndarray, registry: LinkerRegistry) -> tuple[np.ndarray, list[np.ndarray]]:
    """(the point of every node [n, 3]: the atom of an explicit node, the heavy-atom centroid of a block; the candidate
    donors of every block [K - 1, 3], in block order) from atom positions in expansion order."""
    assert positions.ndim == 2 and positions.shape[1] == 3
    offsets = atom_offsets(row, registry)
    points, donors = np.zeros((len(offsets), 3)), []
    for u, offset in enumerate(offsets):
        if row["role"][u] != ROLE_BLOCK:
            points[u] = positions[offset]
            continue
        linker = registry.types[row["block_id"][u]]
        points[u] = positions[[offset + p for p in linker["heavy"]]].mean(0)
        donors.append(positions[[offset + int(p) for p in linker["cand"]]].reshape(-1, 3))
    return points, donors
