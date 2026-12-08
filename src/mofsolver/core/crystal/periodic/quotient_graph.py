# quotient_graph.py
"""Labelled quotient graph of a periodic structure (thesis, Section 'Periodic Graphs')."""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form

from mofsolver.core.graphs.connectivity import connected_node_groups

from .adjacency import PeriodicAdjacency
from .component import PeriodicComponent
from .edge import PeriodicEdge


class QuotientGraph:
    """Nodes 0..n-1 (atoms or building units of one cell) and canonical periodic edges.

    A node u carries a lattice translation t_u (its gauge); the voltage of a cycle is the sum of the shifts along it.
    The voltages of a component span a sublattice of Z^3 whose rank is the periodic dimension of the component.
    """

    def __init__(self, n_nodes: int, edges: Iterable[tuple[int, int, Iterable[int]]]) -> None:
        self.n_nodes = n_nodes
        self.edges = self.canonical_edges(edges)

    @staticmethod
    def canonical_edges(edges: Iterable[tuple[int, int, Iterable[int]]]) -> list[PeriodicEdge]:
        """Sorted unique canonical edges; a self-edge with zero shift has no meaning and is dropped."""
        canonical = {PeriodicEdge.of(*edge).canonical() for edge in edges}
        return sorted(edge for edge in canonical if not edge.is_zero_self_edge())

    def components(self) -> list[list[int]]:
        """Connected components (increasing node indices), largest first, ties by smallest node."""
        groups = connected_node_groups(self.n_nodes, [(edge.source, edge.target) for edge in self.edges])
        return sorted(groups, key=lambda nodes: (-len(nodes), nodes[0]))

    def node_potentials(self) -> np.ndarray:
        """Spanning forest grown from the smallest node of each component: p_v = p_u + s on tree edges."""
        potentials = PeriodicAdjacency(self.edges).spanning_translations(range(self.n_nodes))
        return np.array([potentials[node] for node in range(self.n_nodes)], np.int64).reshape(-1, 3)  # [n, 3]

    def cycle_voltages(self) -> list[tuple[int, np.ndarray]]:
        """(source node, p_i + s - p_j) of every edge outside the spanning forest whose cycle carries a translation."""
        potentials = self.node_potentials()  # [n, 3]
        voltages = []
        for source, target, shift in self.edges:
            voltage = potentials[source] + np.asarray(shift) - potentials[target]  # [3]
            if voltage.any():
                voltages.append((source, voltage))
        return voltages

    def periodic_components(self) -> list[PeriodicComponent]:
        """Components in the order of `components`, each with the rank and index of its voltage lattice."""
        components = self.components()
        owner = {node: k for k, nodes in enumerate(components) for node in nodes}
        voltages_of: list[list[np.ndarray]] = [[] for _ in components]
        for node, voltage in self.cycle_voltages():
            voltages_of[owner[node]].append(voltage)
        return [
            PeriodicComponent(nodes, *self._voltage_lattice(voltages))
            for nodes, voltages in zip(components, voltages_of, strict=True)
        ]

    @staticmethod
    def _voltage_lattice(voltages: Sequence[np.ndarray]) -> tuple[int, int | None]:
        """(rank, index) of the sublattice L of Z^3 spanned by the voltages, from its Hermite normal form H:
        rank = number of columns of H, index = [Z^3 : L] = |det H| for rank 3 (the number of disjoint copies into which
        a connected quotient graph unfolds; > 1 means interpenetration)."""
        if not voltages:
            return 0, None
        basis = hermite_normal_form(Matrix(np.array(voltages, dtype=np.int64).T.tolist()))  # [3, rank]
        assert basis.shape[0] == 3
        rank = basis.shape[1]
        return rank, abs(int(basis.det())) if rank == 3 else None

    def connectivity_summary(self) -> dict:
        components = self.periodic_components()
        main = components[0] if components else PeriodicComponent([], 0, None)
        return dict(
            n_components=len(components),
            main_size=main.size,
            main_rank=main.rank,
            main_index=main.index,
            ranks=Counter(component.rank for component in components),
            isolated=sum(1 for component in components if component.size == 1),
            framework_3d=main.rank == 3,
        )

    def gauge_transformed(self, translations: np.ndarray) -> "QuotientGraph":
        """Node u moved by t_u: s_ij -> s_ij + t_i - t_j."""
        assert translations.shape == (self.n_nodes, 3)
        moved = [
            (source, target, np.asarray(shift) + translations[source] - translations[target])
            for source, target, shift in self.edges
        ]
        return QuotientGraph(self.n_nodes, moved)

    def max_abs_shift(self) -> int:
        return max([max(abs(component) for component in edge.shift) for edge in self.edges] + [0])
