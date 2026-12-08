# model_bonds.py
"""Bond graph from which the data of the models are built (thesis, Section 'Derived Representations')."""

import numpy as np
from ase.data import covalent_radii

from mofsolver import paths
from mofsolver.core.chemistry.elements import MONOVALENT, metal_mask
from mofsolver.core.crystal.periodic.edge import PeriodicEdge
from mofsolver.core.crystal.periodic.quotient_graph import QuotientGraph
from mofsolver.core.crystal.structure import Structure

from .metal_corrected_bond_rule import MetalCorrectedBondRule


class ModelBondPerception:
    """Canonical bonds of the metal-corrected rule. On hMOF-100, whose neighbouring substituents overlap (Br...Br 2.7 A,
    H...C 1.4 A), every H, F, Cl, Br and I keeps only its non-metal bond with the smallest d_ij / (r_i + r_j); its metal
    bonds are kept.

    The evaluator perceives its graphs without this cleaning, so that such overlaps still count against validity.
    """

    def __init__(self, dataset: str = paths.DATASET) -> None:
        self.clean_monovalent = dataset == "hmof"
        self.rule = MetalCorrectedBondRule()
        self.version = "bond_list_pair_tol_v2(0.45,0.75,max_metal_c=2.6)" + (
            "+monovalent_clean" if self.clean_monovalent else ""
        )

    def bonds(self, record: dict) -> list[PeriodicEdge]:
        structure = Structure.from_record(record)
        bonds = QuotientGraph.canonical_edges(self.rule.bonds(structure.to_atoms()))
        return sorted(self._keep_shortest_monovalent_bonds(bonds, structure)) if self.clean_monovalent else bonds

    @staticmethod
    def _keep_shortest_monovalent_bonds(bonds: list[PeriodicEdge], structure: Structure) -> list[PeriodicEdge]:
        numbers, lattice, fractional = structure
        metal = metal_mask(numbers)  # [N]
        radii = covalent_radii[numbers]  # [N]

        def relative_length(edge: PeriodicEdge) -> float:
            i, j, shift = edge
            return np.linalg.norm((fractional[j] + np.asarray(shift) - fractional[i]) @ lattice) / (radii[i] + radii[j])

        shortest: dict[int, PeriodicEdge] = {}
        nonmetal_bonds = [
            edge for edge in bonds if not (metal[edge.source] or metal[edge.target] or edge.source == edge.target)
        ]
        for edge in nonmetal_bonds:
            for atom in (edge.source, edge.target):
                if numbers[atom] in MONOVALENT and (
                    atom not in shortest or relative_length(edge) < relative_length(shortest[atom])
                ):
                    shortest[atom] = edge

        def is_dropped(edge: PeriodicEdge) -> bool:
            if metal[edge.source] or metal[edge.target]:
                return False
            return any(
                numbers[atom] in MONOVALENT and shortest[atom] != edge
                for atom in (edge.source, edge.target)
                if atom in shortest
            )

        return [edge for edge in bonds if not is_dropped(edge)]
