# candidate_slots.py
"""Candidate slots of a compared method: the draws of every target in order, the remaining slots empty."""

from collections.abc import Iterable

import numpy as np
from pymatgen.core import Structure


def filled_slots(targets: Iterable[int], draws: dict[int, list[dict]], count: int) -> list[dict]:
    """`count` slots per target: its first draws (z, lat, frac, meta), then empty slots."""
    slots = []
    for target in targets:
        own = draws.get(target, [])
        slots += [{"target": target, "k": k} | (own[k] if k < len(own) else {}) for k in range(count)]
    return slots


def structure_draw(structure: Structure, meta: dict) -> dict:
    return {
        "z": np.array([species.Z for species in structure.species]),
        "lat": np.asarray(structure.lattice.matrix, float),
        "frac": np.asarray(structure.frac_coords, float),
        "meta": meta,
    }
