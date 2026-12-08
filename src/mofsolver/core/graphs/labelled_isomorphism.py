# labelled_isomorphism.py
"""Isomorphism of graphs whose nodes carry an element z and a role: Weisfeiler-Lehman refinement of the labels, a
comparison of the refined label multisets, then VF2 on (z, role, refined label)."""

import hashlib

import networkx as nx

from mofsolver.utils.parallel.time_limit import TimeLimit
from mofsolver.utils.parallel.time_limit_error import TimeLimitError

ROUNDS = 4
SAME_LABELS = nx.algorithms.isomorphism.categorical_node_match(["z", "role", "wl"], [None, None, None])


def refine(graph: nx.Graph, rounds: int = ROUNDS) -> nx.Graph:
    """Sets node attribute wl: the label 'z|role' hashed `rounds` times with the sorted labels of the neighbours."""
    labels = {node: f"{data['z']}|{data['role']}" for node, data in graph.nodes(data=True)}
    for _ in range(rounds):
        labels = {
            node: hashlib.sha256(
                (labels[node] + "|" + "|".join(sorted(labels[m] for m in graph.neighbors(node)))).encode()
            ).hexdigest()
            for node in graph.nodes
        }
    nx.set_node_attributes(graph, labels, "wl")
    return graph


def isomorphic(first: nx.Graph, second: nx.Graph, timeout: int | None = None) -> bool | None:
    """Refined graphs; None when VF2 exceeds `timeout` seconds."""
    if sorted(d["wl"] for _, d in first.nodes(data=True)) != sorted(d["wl"] for _, d in second.nodes(data=True)):
        return False
    if timeout is None:
        return bool(nx.is_isomorphic(first, second, node_match=SAME_LABELS))
    try:
        with TimeLimit(timeout):
            return bool(nx.is_isomorphic(first, second, node_match=SAME_LABELS))
    except TimeLimitError:
        return None
