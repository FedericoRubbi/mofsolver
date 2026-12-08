# distance_bond_rule.py
"""Bond perception by interatomic distance with a larger tolerance for metal contacts (thesis, app. 'The Evaluator')."""

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list

from mofsolver.core.chemistry.elements import metal_mask
from mofsolver.core.crystal.periodic.edge import PeriodicEdge


class DistanceBondRule:
    """Atoms i and j (j in the image translated by s) are bonded when d_ij < r_i + r_j + tol, with
    tol = `tolerance_metal` if either atom is a metal and `tolerance_nonmetal` otherwise.

    Coordination bonds are longer than the sum of covalent radii that fits organic bonds: a uniform tolerance suited to
    the organic part breaks metal-ligand bonds, and one suited to the metals bonds adsorbed guests to the framework.
    """

    def __init__(self, tolerance_nonmetal: float = 0.45, tolerance_metal: float = 0.75) -> None:
        self.tolerance_nonmetal = tolerance_nonmetal
        self.tolerance_metal = tolerance_metal

    def bonds(self, atoms: Atoms) -> list[PeriodicEdge]:
        """Bonds (i, j, s) with i < j in the order of the ASE neighbour list; bonds to own images are omitted."""
        numbers = atoms.get_atomic_numbers()
        radii = covalent_radii[numbers]  # [N]
        metal = metal_mask(numbers)  # [N]
        largest_radius = float(radii.max()) if len(radii) else 0.0
        cutoff = 2 * largest_radius + max(self.tolerance_nonmetal, self.tolerance_metal)
        first, second, shifts = neighbor_list("ijS", atoms, cutoff)  # [P], [P], [P, 3]
        keep = first < second
        first, second, shifts = first[keep], second[keep], shifts[keep]
        if len(first) == 0:
            return []
        vectors = atoms.positions[second] + shifts @ atoms.cell.array - atoms.positions[first]  # [P, 3]
        distances = np.linalg.norm(vectors, axis=1)  # [P]
        tolerance = np.where(metal[first] | metal[second], self.tolerance_metal, self.tolerance_nonmetal)  # [P]
        bonded = distances < radii[first] + radii[second] + tolerance  # [P]
        return [PeriodicEdge.of(i, j, s) for i, j, s in zip(first[bonded], second[bonded], shifts[bonded], strict=True)]
