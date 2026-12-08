# metal_corrected_bond_rule.py
"""Distance rule with two corrections of the metal contacts (thesis, Section 'Derived Representations')."""

import numpy as np
from ase import Atoms

from mofsolver.core.chemistry.elements import CARBON, HYDROGEN, metal_mask
from mofsolver.core.crystal.periodic.adjacency import PeriodicAdjacency
from mofsolver.core.crystal.periodic.edge import PeriodicEdge

from .distance_bond_rule import DistanceBondRule


class MetalCorrectedBondRule(DistanceBondRule):
    """The distance rule, after which

    (a) a metal-hydrogen pair is never a bond;
    (b) a metal-carbon pair (m, c) is a bond only if d_mc <= `max_metal_carbon` and the contact is not second-shell: it
        is dropped when a non-metal neighbour v of c, other than H or C, is itself bonded to the same image of m.

    With the 0.75 A metal tolerance, the carbon of a chelating carboxylate (M-C about 2.8 A for d- and p-block metals,
    3.3 A for f-block and heavy s- and p-block metals) and C-H...M or O-H...M contacts are otherwise read as bonds.
    Non-metal bonds are those of the distance rule.
    """

    def __init__(
        self, tolerance_nonmetal: float = 0.45, tolerance_metal: float = 0.75, max_metal_carbon: float = 2.6
    ) -> None:
        super().__init__(tolerance_nonmetal, tolerance_metal)
        self.max_metal_carbon = max_metal_carbon

    def bonds(self, atoms: Atoms) -> list[PeriodicEdge]:
        bonds = super().bonds(atoms)
        numbers = atoms.get_atomic_numbers()
        metal = metal_mask(numbers)  # [N]
        nonmetal_adjacency = PeriodicAdjacency(edge for edge in bonds if not (metal[edge.source] or metal[edge.target]))
        metal_contacts = {  # (metal, atom, image of the atom relative to the metal)
            PeriodicEdge.of(*self._from_metal(edge, metal))
            for edge in bonds
            if metal[edge.source] != metal[edge.target]
        }
        kept = []
        for edge in bonds:
            if metal[edge.source] == metal[edge.target]:
                kept.append(edge)
                continue
            metal_atom, atom, image = self._from_metal(edge, metal)
            if numbers[atom] == HYDROGEN:
                continue
            if numbers[atom] == CARBON:
                distance = np.linalg.norm(
                    atoms.positions[atom] + image @ atoms.cell.array - atoms.positions[metal_atom]
                )
                second_shell = any(
                    PeriodicEdge.of(metal_atom, neighbour, image + shift) in metal_contacts
                    for neighbour, shift in nonmetal_adjacency.neighbours(atom)
                    if numbers[neighbour] not in (HYDROGEN, CARBON)
                )
                if distance > self.max_metal_carbon or second_shell:
                    continue
            kept.append(edge)
        return kept

    @staticmethod
    def _from_metal(edge: PeriodicEdge, metal: np.ndarray) -> tuple[int, int, np.ndarray]:
        """(metal, other atom, image of the other atom relative to the metal) of a metal - non-metal edge."""
        shift = np.asarray(edge.shift, dtype=np.int64)
        if metal[edge.source]:
            return edge.source, edge.target, shift
        return edge.target, edge.source, -shift
