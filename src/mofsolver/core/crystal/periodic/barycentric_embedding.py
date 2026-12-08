# barycentric_embedding.py
"""Barycentric (equilibrium) placement of a periodic net, from its quotient graph alone."""

import numpy as np

from .quotient_graph import QuotientGraph


class BarycentricEmbedding:
    """Fractional positions x minimising sum over edges of |x_j + s_ij - x_i|^2, one node of each component pinned at 0.

    Each non-self edge contributes the equation x_j - x_i = -s_ij; the overdetermined system D x = -s is solved by least
    squares.
    """

    def __init__(self, graph: QuotientGraph) -> None:
        self.graph = graph

    def positions(self) -> np.ndarray:
        positions = np.zeros((self.graph.n_nodes, 3))  # [n, 3]
        for nodes in self.graph.components():
            if len(nodes) == 1:
                continue
            local = {node: k for k, node in enumerate(nodes)}
            rows = [(local[i], local[j], np.asarray(s, float)) for i, j, s in self.graph.edges if i in local and i != j]
            incidence = np.zeros((len(rows), len(nodes)))  # [E, m]
            right_hand_side = np.zeros((len(rows), 3))  # [E, 3]
            for row, (i, j, shift) in enumerate(rows):
                incidence[row, i] -= 1.0
                incidence[row, j] += 1.0
                right_hand_side[row] = -shift
            solution, *_ = np.linalg.lstsq(incidence[:, 1:], right_hand_side, rcond=None)  # [m - 1, 3]
            positions[nodes[1:]] = solution
        assert positions.shape == (self.graph.n_nodes, 3)
        return positions

    def wrapping_gauge(self, decimals: int = 6) -> tuple[QuotientGraph, np.ndarray]:
        """Translations t = -floor(x) moving every barycentric position into [0, 1)^3, and the graph in that gauge."""
        rounded = np.round(self.positions(), decimals)  # [n, 3]
        translations = -np.floor(rounded).astype(np.int64)  # [n, 3]
        return self.graph.gauge_transformed(translations), translations
