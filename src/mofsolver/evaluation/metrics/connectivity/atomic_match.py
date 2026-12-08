# atomic_match.py
"""Exact match at atom level: the atomic graph of a generated connectivity (block interiors as given, bonds between
explicit atoms from the adjacency, metal-candidate bonds from the channels) against the reference graph."""

import networkx as nx
import numpy as np

from mofsolver.core.graphs.labelled_isomorphism import isomorphic, refine
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL

from .block_match import node_role

TIMEOUT = 60  # s


def atomic_graph(row: dict, adjacency: np.ndarray | None = None, channels: np.ndarray | None = None) -> nx.Graph:
    """Nodes are the atoms (element, linker type or explicit role); without adjacency and channels, the reference."""
    atoms, node_of = int(row["atomic_nodes"]), row["atom_node"]
    graph = nx.Graph()
    for atom in range(atoms):
        graph.add_node(atom, z=int(row["atom_z"][atom]), role=node_role(row, int(node_of[atom])))
    if adjacency is None:
        graph.add_edges_from((int(i), int(j)) for i, j in row["atomic_bonds"])
        return refine(graph)
    n = len(row["z"])
    adjacency = np.asarray(adjacency)[:n, :n]
    graph.add_edges_from((int(i), int(j)) for i, j in row["atomic_bonds"] if node_of[i] == node_of[j])
    explicit = np.where(row["role"] != ROLE_BLOCK)[0]
    atom_of = {int(node_of[a]): a for a in range(atoms) if row["role"][node_of[a]] != ROLE_BLOCK}
    graph.add_edges_from(
        (atom_of[int(i)], atom_of[int(j)]) for i in explicit for j in explicit if i < j and adjacency[i, j] == 1
    )
    for metal in np.where(row["role"] == ROLE_METAL)[0]:
        for block in np.where(row["role"] == ROLE_BLOCK)[0]:
            candidates = row["cand_atoms"][block]
            graph.add_edges_from(
                (atom_of[int(metal)], int(candidates[k]))
                for k in range(int(row["block_K"][block]) - 1)
                if channels[metal, block, k] == 1
            )
    return refine(graph)


def exact_match_atomic(row: dict, adjacency: np.ndarray, channels: np.ndarray, timeout: int = TIMEOUT) -> bool | None:
    """None when VF2 exceeds the time limit; False for structures whose reference needs the wildcard."""
    if row.get("atomic_unreachable", False):
        return False
    target, predicted = atomic_graph(row), atomic_graph(row, adjacency, channels)
    if target.number_of_edges() != predicted.number_of_edges():
        return False
    return isomorphic(target, predicted, timeout)
