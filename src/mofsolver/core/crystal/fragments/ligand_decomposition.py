# ligand_decomposition.py
"""Ligands of a structure: the finite components of its non-metal atoms once bonds to metals are cut, unwrapped."""

from collections.abc import Sequence

import numpy as np

from mofsolver.core.chemistry.elements import metal_mask
from mofsolver.core.crystal.periodic.adjacency import PeriodicAdjacency
from mofsolver.core.crystal.periodic.edge import PeriodicEdge

from .bonded_fragment import BondedFragment


class LigandDecomposition:
    """membership [N] ligand of every atom (-1 for metals and atoms left explicit), components (sorted atom lists) and
    the integer image [N, 3] of every ligand atom that unwraps it relative to the root of its ligand (zero elsewhere).

    A component bonded to its own periodic image (a cycle carrying a lattice translation) is not a ligand: ValueError
    'periodic_ligand_winding'. With `organic_only`, components without a C-C or C-H bond stay explicit atoms.
    """

    def __init__(
        self, atomic_numbers: Sequence[int], edges: Sequence[PeriodicEdge], organic_only: bool = False
    ) -> None:
        atomic_numbers = np.asarray(atomic_numbers, np.int64)  # [N]
        assert atomic_numbers.ndim == 1
        metal = metal_mask(atomic_numbers)  # [N]
        adjacency = PeriodicAdjacency(edge for edge in edges if not (metal[edge[0]] or metal[edge[1]]))
        self.membership = np.full(len(atomic_numbers), -1, np.int64)  # [N]
        self.images = np.zeros((len(atomic_numbers), 3), np.int64)  # [N, 3]
        self.components: list[list[int]] = []
        for root in np.where(~metal)[0]:
            if self.membership[root] >= 0:
                continue
            component, image = self._unwrap(int(root), adjacency)
            if organic_only and not self._is_organic(atomic_numbers, component, edges):
                continue
            self.membership[component] = len(self.components)
            for atom in component:
                self.images[atom] = image[atom]
            self.components.append(sorted(component))

    @staticmethod
    def _unwrap(root: int, adjacency: PeriodicAdjacency) -> tuple[list[int], dict[int, np.ndarray]]:
        """Depth-first traversal from the root; a second path to an atom must reach the same image."""
        image = {root: np.zeros(3, dtype=np.int64)}  # atom -> [3]
        stack, component = [root], []
        while stack:
            atom = stack.pop()
            component.append(atom)
            for neighbour, step in adjacency.neighbours(atom):
                proposed = image[atom] + step  # [3]
                if neighbour not in image:
                    image[neighbour] = proposed
                    stack.append(neighbour)
                elif not np.array_equal(image[neighbour], proposed):
                    raise ValueError("periodic_ligand_winding")
        return component, image

    @staticmethod
    def _is_organic(atomic_numbers: np.ndarray, component: Sequence[int], edges: Sequence[PeriodicEdge]) -> bool:
        members = set(component)
        internal = [edge for edge in edges if edge[0] in members and edge[1] in members]
        return BondedFragment.has_organic_bond(atomic_numbers, internal)
