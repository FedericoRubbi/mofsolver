# relaxation_input.py
"""Input records of the restrained relaxation (assembly.relaxation.restrained_relaxation) from a placed structure and its supplied bonds."""

import collections

import numpy as np

from mofsolver.core.chemistry.elements import metal_mask

# restraint constants, selected on 80 held-out validation structures; {} selects the defaults of restrained_relaxation
# (K_soft 2, k_rep 5, pull of the nearest image only)
RESTRAINT = {"K_soft": 10.0, "k_rep": 10.0, "multi": True}


def supplied_pairs(edges: list) -> collections.Counter:
    """(i, j) -> number of supplied images."""
    return collections.Counter((int(i), int(j)) for i, j, _ in edges)


def restraint_list(z: np.ndarray, pairs: dict, multi: bool = False) -> list[list]:
    """[i, j, 'stiff' | 'soft'] of the single-image supplied bonds (stiff between non-metals, soft with a metal); with
    multi, every supplied bond as [i, j, kind, multiplicity] (the restraint pulls the nearest `multiplicity` images)."""
    metal = metal_mask(z)
    kinds = {pair: "soft" if (metal[pair[0]] or metal[pair[1]]) else "stiff" for pair in pairs}
    if multi:
        return [[i, j, kinds[(i, j)], int(mu)] for (i, j), mu in pairs.items() if i != j]
    return [[i, j, kinds[(i, j)]] for (i, j), mu in pairs.items() if mu == 1 and i != j]


def relaxation_item(
    identifier: str,
    z: np.ndarray,
    lattice: np.ndarray,
    fractional: np.ndarray,
    pairs: dict,
    restraint: dict | None = None,
) -> dict:
    """{id, z, metal, lattice, frac, restraints, bonded, restraint}; restraint: the constants (K_soft, K_stiff, k_rep,
    multi) overriding the defaults, None for RESTRAINT."""
    z, constants = np.asarray(z), dict(RESTRAINT if restraint is None else restraint)
    return {
        "id": identifier,
        "z": z.tolist(),
        "metal": metal_mask(z).tolist(),
        "lattice": np.asarray(lattice).tolist(),
        "frac": np.asarray(fractional).tolist(),
        "restraints": restraint_list(z, pairs, multi=constants.pop("multi", False)),
        "bonded": [[int(i), int(j)] for (i, j) in pairs],
        "restraint": constants,
    }
