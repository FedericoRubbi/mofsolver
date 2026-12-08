# adjacency.py
"""Adjacency of a periodic graph with the lattice translation of every step."""

from collections.abc import Iterable

import numpy as np

from .edge import PeriodicEdge


class PeriodicAdjacency:
    """node -> [(neighbour, shift)]: an edge (i, j, s) is the step i -> j by s and j -> i by -s, in edge order."""

    def __init__(self, edges: Iterable[PeriodicEdge]) -> None:
        self._neighbours: dict[int, list[tuple[int, np.ndarray]]] = {}
        for source, target, shift in edges:
            step = np.asarray(shift, dtype=np.int64)  # [3]
            self._neighbours.setdefault(source, []).append((target, step))
            self._neighbours.setdefault(target, []).append((source, -step))

    def neighbours(self, node: int) -> list[tuple[int, np.ndarray]]:
        return self._neighbours.get(node, [])

    def spanning_translations(self, roots: Iterable[int]) -> dict[int, np.ndarray]:
        """Depth-first spanning forest from each root not yet reached: t_root = 0 and t_v = t_u + s_uv on tree edges.

        t_v is the image of node v that is bonded, through the tree, to the home image of the root.
        """
        translations: dict[int, np.ndarray] = {}
        for root in roots:
            if root in translations:
                continue
            translations[root] = np.zeros(3, np.int64)  # [3]
            stack = [root]
            while stack:
                node = stack.pop()
                for neighbour, step in self.neighbours(node):
                    if neighbour not in translations:
                        translations[neighbour] = translations[node] + step  # [3]
                        stack.append(neighbour)
        return translations
