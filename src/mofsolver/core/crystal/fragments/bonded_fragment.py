# bonded_fragment.py
"""Connected group of atoms of a periodic bond graph: a ligand, a guest or an inorganic part."""

from collections.abc import Sequence

import networkx as nx
import numpy as np
from ase import Atoms

from mofsolver.core.chemistry.elements import CARBON, HYDROGEN, metal_mask
from mofsolver.core.chemistry.openbabel_smiles import smiles_from_coordinates
from mofsolver.core.crystal.periodic.adjacency import PeriodicAdjacency
from mofsolver.core.crystal.periodic.edge import PeriodicEdge
from mofsolver.core.graphs.connectivity import connected_node_groups


class BondedFragment:
    def __init__(self, members: Sequence[int], atoms: Atoms, bonds: Sequence[PeriodicEdge]) -> None:
        self.members = list(members)
        self.atoms = atoms
        member_set = set(self.members)
        self.internal_bonds = [edge for edge in bonds if edge[0] in member_set and edge[1] in member_set]
        self.bonds = bonds

    @staticmethod
    def split(indices: Sequence[int], bonds: Sequence[PeriodicEdge]) -> list[list[int]]:
        """Connected components of the subgraph on `indices`, periodicity ignored; ordered by their first member."""
        local = {atom: k for k, atom in enumerate(indices)}
        internal = [(local[i], local[j]) for i, j, _ in bonds if i in local and j in local]
        groups = connected_node_groups(len(indices), internal)
        return [sorted(int(indices[k]) for k in group) for group in groups]

    def unwrapped_positions(self) -> np.ndarray:
        """Cartesian positions of the members in one connected image, accumulating lattice translations along bonds."""
        translations = PeriodicAdjacency(self.internal_bonds).spanning_translations([self.members[0]])
        cell = self.atoms.cell.array  # [3, 3]
        positions = np.array(
            [self.atoms.positions[atom] + translations.get(atom, np.zeros(3)) @ cell for atom in self.members]
        )
        assert positions.shape == (len(self.members), 3)
        return positions  # [M, 3]

    def graph_hash(self) -> str:
        """Weisfeiler-Lehman hash of the element-labelled bond graph; independent of bond orders and protonation."""
        graph = nx.Graph()
        graph.add_nodes_from((atom, {"el": int(self.atoms.numbers[atom])}) for atom in self.members)
        graph.add_edges_from((i, j) for i, j, _ in self.internal_bonds)
        return nx.weisfeiler_lehman_graph_hash(graph, node_attr="el", iterations=4)

    def smiles(self) -> str:
        """Open Babel canonical SMILES of the unwrapped fragment (a label; empty when Open Babel fails)."""
        return smiles_from_coordinates(self.atoms.numbers[self.members], self.unwrapped_positions())

    def metal_contacts(self) -> int:
        """Distinct metal atoms bonded to the fragment: >= 2 bridges metal centres (a linker), 1 is terminal."""
        metal = metal_mask(self.atoms.numbers)  # [N]
        member_set = set(self.members)
        contacts = set()
        for i, j, _ in self.bonds:
            if i in member_set and metal[j]:
                contacts.add(j)
            elif j in member_set and metal[i]:
                contacts.add(i)
        return len(contacts)

    def is_organic(self) -> bool:
        return self.has_organic_bond(self.atoms.numbers, self.internal_bonds)

    @staticmethod
    def has_organic_bond(atomic_numbers: np.ndarray, bonds: Sequence[PeriodicEdge]) -> bool:
        """A C-C or C-H bond among `bonds`: formate, acetate, oxalate and DMF are organic; oxo, hydroxo, water, halides,
        cyanide, carbonate, CO and CO2 are not."""
        pairs = ({CARBON}, {CARBON, HYDROGEN})
        return any({int(atomic_numbers[i]), int(atomic_numbers[j])} in pairs for i, j, _ in bonds)
