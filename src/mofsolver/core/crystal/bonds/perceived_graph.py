# perceived_graph.py
"""Bond graph perceived from the geometry of a structure by the metal-corrected distance rule, in its own basis."""

from collections import Counter
from collections.abc import Iterable, Sequence

import networkx as nx
import numpy as np
from ase import Atoms

from mofsolver.core.chemistry.elements import CARBON
from mofsolver.core.crystal.periodic.edge import PeriodicEdge
from mofsolver.core.crystal.periodic.quotient_graph import QuotientGraph

from .metal_corrected_bond_rule import MetalCorrectedBondRule


class PerceivedGraph:
    def __init__(self, atomic_numbers: Sequence[int], lattice: np.ndarray, fractional: np.ndarray) -> None:
        z, lattice, fractional = (
            np.asarray(atomic_numbers, int),
            np.asarray(lattice, float),
            np.asarray(fractional, float),
        )
        assert lattice.shape == (3, 3) and fractional.shape == (len(z), 3)
        atoms = Atoms(numbers=z, scaled_positions=fractional % 1.0, cell=lattice, pbc=True)
        self.edges = QuotientGraph.canonical_edges(MetalCorrectedBondRule().bonds(atoms))

    @staticmethod
    def pair_counts(edges: Iterable[PeriodicEdge]) -> Counter:
        """(i, j) -> number of bonds between atoms i and j over all images."""
        return Counter((i, j) for i, j, _ in edges)

    @staticmethod
    def nonmetal_components(n: int, pairs: dict, metal: np.ndarray) -> np.ndarray:
        """Component of every atom in the non-metal graph (-1 for metals and isolated atoms)."""
        nonmetal_edges = [(a, b, (0, 0, 0)) for (a, b) in pairs if not metal[a] and not metal[b]]
        ligand = -np.ones(n, int)  # [n]
        for k, component in enumerate(QuotientGraph(n, nonmetal_edges).components()):
            if len(component) > 1 and not metal[component[0]]:
                ligand[component] = k
        return ligand

    @staticmethod
    def organic_hashes(z: np.ndarray, pairs: dict, metal: np.ndarray) -> list[str]:
        """Sorted Weisfeiler-Lehman hashes of the non-metal components that contain carbon."""
        graph = nx.Graph()
        graph.add_nodes_from(a for a in range(len(z)) if not metal[a])
        graph.add_edges_from((a, b) for (a, b) in pairs if not metal[a] and not metal[b] and a != b)
        nx.set_node_attributes(graph, {a: str(int(z[a])) for a in graph.nodes}, "el")
        return sorted(
            nx.weisfeiler_lehman_graph_hash(graph.subgraph(c), node_attr="el", iterations=4)
            for c in nx.connected_components(graph)
            if any(int(z[a]) == CARBON for a in c)
        )
