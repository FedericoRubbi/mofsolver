# connectivity.py
"""Connected components of an undirected graph, periodicity ignored."""

from collections.abc import Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def connected_node_groups(n_nodes: int, pairs: Sequence[tuple[int, int]]) -> list[list[int]]:
    """Nodes 0..n-1 grouped by component; groups ordered by their smallest node, nodes in increasing order."""
    if n_nodes == 0:
        return []
    sources, targets = zip(*pairs, strict=True) if pairs else ((), ())
    adjacency = coo_matrix((np.ones(len(sources)), (sources, targets)), shape=(n_nodes, n_nodes))  # [n, n] sparse
    _, labels = connected_components(adjacency, directed=False)  # [n], numbered in order of first appearance
    groups: dict[int, list[int]] = {}
    for node, label in enumerate(labels):
        groups.setdefault(label, []).append(node)
    return list(groups.values())
