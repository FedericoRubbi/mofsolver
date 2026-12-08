# linker_graph.py
"""Molecular graph of a linker type in canonical positions, with its heavy-atom skeleton."""

from collections.abc import Sequence

import networkx as nx
import numpy as np

from mofsolver.core.chemistry.elements import HYDROGEN


class LinkerGraph:
    def __init__(self, atomic_numbers: Sequence[int], edges: Sequence[Sequence[int]]) -> None:
        self.atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64)  # [n]
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(len(self.atomic_numbers)))
        self.graph.add_edges_from((int(i), int(j)) for i, j in edges)
        self.heavy = [int(p) for p in np.where(self.atomic_numbers != HYDROGEN)[0]]

    @classmethod
    def of_type(cls, type_record: dict) -> "LinkerGraph":
        return cls(type_record["z"], type_record["edges"])

    def hydrogen_count(self, position: int) -> int:
        return sum(1 for v in self.graph.neighbors(position) if self.atomic_numbers[v] == HYDROGEN)

    def heavy_degree(self, position: int) -> int:
        return sum(1 for v in self.graph.neighbors(position) if self.atomic_numbers[v] != HYDROGEN)

    def heavy_skeleton(self) -> nx.Graph:
        """The subgraph of the heavy atoms, relabelled 0..n_heavy-1 in canonical order."""
        row = {position: k for k, position in enumerate(self.heavy)}
        return nx.relabel_nodes(self.graph.subgraph(self.heavy), row)
