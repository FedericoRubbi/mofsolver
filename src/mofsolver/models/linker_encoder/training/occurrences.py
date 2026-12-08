# occurrences.py
"""In-crystal occurrences of the linker types: the heavy-atom coordinates of the blocks of coarse rows."""

import glob

import numpy as np

from mofsolver.core.representation.coarse.roles import ROLE_BLOCK


def occurrences(patterns: str, cap: int) -> dict[str, list[np.ndarray]]:
    """Heavy-atom coordinates of the blocks of the coarse rows, at most `cap` per type."""
    found: dict[str, list[np.ndarray]] = {}
    for path in sorted(path for pattern in patterns.split(",") for path in glob.glob(pattern)):
        for row in np.load(path, allow_pickle=True):
            if row.get("block_xyz") is None:
                continue
            for node in np.where(row["role"] == ROLE_BLOCK)[0]:
                coordinates = row["block_xyz"][node]
                if coordinates is None:
                    continue
                listed = found.setdefault(row["block_id"][node], [])
                if len(listed) < cap:
                    listed.append(coordinates)
    return found
