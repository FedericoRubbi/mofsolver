# connectivity_match.py
"""Connectivity match: labelled isomorphism of two coarse bond graphs (thesis, Section 'Connectivity and Structure Match
Rates')."""

import networkx as nx
import numpy as np

from mofsolver.core.graphs.labelled_isomorphism import isomorphic, refine

from .coarse_bond_graph import CoarseBondGraph

LEVELS = ("exact", "net", "inventory")


class ConnectivityMatch:
    """exact      nodes labelled by element or ligand certificate, Weisfeiler-Lehman refined, then VF2: the
               connectivity match;
    net        the same with every ligand labelled alike: the metal-ligand network independently of the ligand types;
    inventory  the multisets of node labels only."""

    @classmethod
    def match(cls, true: CoarseBondGraph, predicted: CoarseBondGraph, level: str = "exact") -> bool:
        first, second = cls.labelled_graph(true, level), cls.labelled_graph(predicted, level)
        if level == "inventory":
            return cls._inventory(first) == cls._inventory(second)
        return isomorphic(first, second)

    @classmethod
    def match_all(cls, true: CoarseBondGraph, predicted: CoarseBondGraph) -> dict[str, bool]:
        return {level: cls.match(true, predicted, level) for level in LEVELS}

    @staticmethod
    def labelled_graph(graph: CoarseBondGraph, level: str = "exact") -> nx.Graph:
        """Node attributes z, role ('residual' or the ligand type; '0' for every ligand at level 'net') and wl, the
        Weisfeiler-Lehman refined label (crystal.labelled_isomorphism)."""
        types = (
            np.where(graph.ligand_instance >= 0, 0, graph.ligand_type) if level == "net" else graph.ligand_type
        )  # [n]
        labelled = nx.Graph()
        for i, z in enumerate(graph.z):
            labelled.add_node(i, z=int(z), role="residual" if graph.ligand_instance[i] < 0 else str(int(types[i])))
        for i, j in zip(*np.where(np.triu(graph.adjacency == 1, 1)), strict=True):
            labelled.add_edge(int(i), int(j))
        return refine(labelled)

    @staticmethod
    def _inventory(graph: nx.Graph) -> list[tuple[int, str]]:
        return sorted((d["z"], d["role"]) for _, d in graph.nodes(data=True))
