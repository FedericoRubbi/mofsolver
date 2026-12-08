# bond_windows.py
"""Distance windows of the geometric refinement. A supplied bond lies within a class-dependent window of the sum of the
covalent radii; a pair that is not supplied stays beyond the distance at which the bond perception of the coarse rows
(core.crystal.bonds.metal_corrected_bond_rule: r_i + r_j + 0.45, + 0.75 with a metal, metal-C 2.6 unless second-shell, metal-H
never) would bond it, plus MARGIN, as in the connectivity restraint of the relaxation."""

import numpy as np

# 5 % / 95 % quantiles of the per-structure minimum / maximum bond ratio over the 2,298 calibration references of the
# evaluator, as multiples of r_i + r_j
BOND_WINDOWS = {"metal-nonmetal": (0.79, 1.35), "metal-metal": (0.88, 1.26), "other": (0.80, 1.10)}
TAU = 0.95  # separation of the pairs the perception never bonds, as a multiple of r_i + r_j
DONOR_FLOOR = 2.1  # donor-metal-donor distance floor (the references reach 2.22 A)
NEVER_BONDED_FLOOR = 1.8  # floor of 1-3 pairs through an atom whose bond to them is never perceived
MARGIN = 0.0  # 9 of the 98 references sit within 0.09 A of the perception distance
HYDROGEN, CARBON = 1, 6


def bond_class(metal: np.ndarray, i: int, j: int) -> str:
    if metal[i] and metal[j]:
        return "metal-metal"
    return "metal-nonmetal" if metal[i] or metal[j] else "other"


def separation(
    z: np.ndarray, metal: np.ndarray, radii: np.ndarray, a: int, b: int, via: int | None = None
) -> float | None:
    """Minimum distance of a pair that is not supplied: the perception distance + MARGIN; None for pairs it never
    bonds (metal-H; metal-C through a donor other than H or C, i.e. second shell), which take a physical floor."""
    if metal[a] != metal[b]:
        other = int(z[b] if metal[a] else z[a])
        if other == HYDROGEN:
            return None
        if other == CARBON:
            second_shell = via is not None and int(z[via]) not in (HYDROGEN, CARBON) and not metal[via]
            return None if second_shell else 2.6 + MARGIN
    return radii[a] + radii[b] + (0.75 if (metal[a] or metal[b]) else 0.45) + MARGIN
