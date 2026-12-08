# block_match.py
"""Exact match of a generated connectivity with the reference at block level (labelled isomorphism of the coarse
graphs: element, role or linker type), and the stored-order scores of the free pairs (diagnostic)."""

import networkx as nx
import numpy as np

from mofsolver.core.graphs.labelled_isomorphism import isomorphic, refine
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK


def node_role(row: dict, node: int) -> str:
    return str(row["block_id"][node]) if row["role"][node] == ROLE_BLOCK else f"r{int(row['role'][node])}"


def coarse_graph(row: dict, adjacency: np.ndarray) -> nx.Graph:
    n = len(row["z"])
    graph = nx.Graph()
    for i in range(n):
        graph.add_node(i, z=int(row["z"][i]), role=node_role(row, i))
    for i, j in zip(*np.where(np.triu(np.asarray(adjacency)[:n, :n] == 1, 1)), strict=True):
        graph.add_edge(int(i), int(j))
    return refine(graph)


def exact_match(row: dict, predicted: np.ndarray) -> bool:
    """False as well when a fixed pair was changed."""
    n = len(row["z"])
    adjacency = np.asarray(predicted)[:n, :n]
    if not np.array_equal(adjacency[row["fixed_mask"]], row["fixed_value"][row["fixed_mask"]]):
        return False
    return isomorphic(coarse_graph(row, row["adjacency"]), coarse_graph(row, adjacency))


def free_scores(row: dict, predicted: np.ndarray) -> dict:
    """Precision, recall and F1 of the bonds of the free pairs in the stored node order (not permutation invariant)."""
    n, free = len(row["z"]), np.triu(row["free_mask"], 1)
    true, guess = row["adjacency"][free].astype(bool), np.asarray(predicted)[:n, :n][free].astype(bool)
    hits, false_positives, misses = (guess & true).sum(), (guess & ~true).sum(), (~guess & true).sum()
    precision = hits / (hits + false_positives) if hits + false_positives else float(not true.any())
    recall = hits / (hits + misses) if hits + misses else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {"precision": float(precision), "recall": float(recall), "f1": float(f1), "edit": int((guess != true).sum())}
    return out | {"n_free": int(free.sum()), "n_positive": int(true.sum())}
