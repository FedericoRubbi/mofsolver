# linker_features.py
"""Input features of the Contrastive Linker Encoder for one linker type (thesis, Section 'Contrastive Linker
Encoder')."""

from collections import Counter
from dataclasses import dataclass

import networkx as nx
import numpy as np

from mofsolver.core.chemistry.elements import HALOGENS, HYDROGEN
from mofsolver.core.chemistry.linkers.linker_graph import LinkerGraph

ELEMENT_CLASS = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4}  # C N O S P; halogen 5, other 6
N_ELEMENT_CLASSES = 7
CATEGORY_SIZES = (101, 7, 5, 7, 2)  # element, heavy degree 0-6, hydrogens 0-4, ring class 0-6, candidate flag
DESCRIPTOR_DIM = 22
MAX_RING = 8


def element_class(atomic_number: int) -> int:
    return ELEMENT_CLASS.get(int(atomic_number), 5 if int(atomic_number) in HALOGENS else 6)


@dataclass
class LinkerFeatures:
    categorical: np.ndarray  # [n_heavy, 5] int64, see CATEGORY_SIZES
    adjacency: np.ndarray  # [n_heavy, n_heavy] float32
    descriptors: np.ndarray  # [DESCRIPTOR_DIM] float32
    candidate_rows: np.ndarray  # [K - 1] int64, heavy-atom row of every candidate
    orbits: np.ndarray  # [n_heavy] int64, automorphism orbit of every heavy atom
    atomic_numbers: np.ndarray  # [n_heavy] int64

    @classmethod
    def of_type(cls, type_record: dict) -> "LinkerFeatures":
        graph = LinkerGraph.of_type(type_record)
        heavy = [int(p) for p in type_record["heavy"]]
        row = {position: k for k, position in enumerate(heavy)}
        skeleton = graph.heavy_skeleton()
        n = len(heavy)
        adjacency = (
            nx.to_numpy_array(skeleton, nodelist=range(n), dtype=np.float32) if n else np.zeros((0, 0), np.float32)
        )
        candidates = {int(c) for c in type_record["cand"]}
        categorical = np.zeros((n, 5), np.int64)
        for k, position in enumerate(heavy):
            categorical[k] = (
                min(int(graph.atomic_numbers[position]), 100),
                min(graph.heavy_degree(position), 6),
                min(graph.hydrogen_count(position), 4),
                cls._ring_class(skeleton, k),
                int(position in candidates),
            )
        candidate_rows = np.asarray([row[int(c)] for c in type_record["cand"]], np.int64)
        return cls(
            categorical=categorical,
            adjacency=adjacency,
            descriptors=cls._descriptors(type_record, graph, skeleton, candidate_rows),
            candidate_rows=candidate_rows,
            orbits=np.asarray([type_record["orbit"][p] for p in heavy], np.int64),
            atomic_numbers=graph.atomic_numbers[heavy],
        )

    @staticmethod
    def _ring_class(skeleton: nx.Graph, atom: int) -> int:
        """Smallest ring through the atom: 0 none, 1..6 for rings of 3..8+ atoms (shortest path to a neighbour without
        that bond, + 1)."""
        sizes = []
        for neighbour in skeleton.neighbors(atom):
            without_bond = nx.restricted_view(skeleton, [], [(atom, neighbour)])
            if nx.has_path(without_bond, atom, neighbour):
                sizes.append(nx.shortest_path_length(without_bond, atom, neighbour) + 1)
        return min(min(sizes), MAX_RING) - 2 if sizes else 0

    @staticmethod
    def _descriptors(
        type_record: dict, graph: LinkerGraph, skeleton: nx.Graph, candidate_rows: np.ndarray
    ) -> np.ndarray:
        """log1p counts of atoms, hydrogens, element classes, candidates and candidate classes; cycle rank; rotatable
        bonds (bridges between non-terminal atoms); candidate graph distances; components; automorphisms."""
        n = skeleton.number_of_nodes()
        heavy_classes = Counter(element_class(graph.atomic_numbers[p]) for p in type_record["heavy"])
        candidate_classes = Counter(element_class(graph.atomic_numbers[p]) for p in type_record["cand"])
        components = nx.number_connected_components(skeleton) if n else 0
        cycle_rank = skeleton.number_of_edges() - n + components
        rotatable = sum(1 for i, j in nx.bridges(skeleton) if skeleton.degree[i] > 1 and skeleton.degree[j] > 1)
        lengths = dict(nx.all_pairs_shortest_path_length(skeleton)) if len(candidate_rows) > 1 else {}
        distances = [
            lengths.get(int(a), {}).get(int(b), 0)
            for k, a in enumerate(candidate_rows)
            for b in candidate_rows[k + 1 :]
        ]
        descriptors = np.array(
            [
                np.log1p(n),
                np.log1p(int((graph.atomic_numbers == HYDROGEN).sum())),
                *[np.log1p(heavy_classes.get(c, 0)) for c in range(N_ELEMENT_CLASSES)],
                np.log1p(len(type_record["cand"])),
                *[np.log1p(candidate_classes.get(c, 0)) for c in (1, 2, 3, 6)],
                np.log1p(max(0, cycle_rank)),
                np.log1p(rotatable),
                np.log1p(max(distances) if distances else 0),
                (np.mean(distances) if distances else 0.0) / 10.0,
                np.log1p(components),
                float(type_record.get("aut_approx", False)),
                np.log1p(len(type_record.get("aut", [1]))),
                1.0 - 1.0 / max(1, n),
            ],
            np.float32,
        )  # [DESCRIPTOR_DIM]
        assert descriptors.shape == (DESCRIPTOR_DIM,)
        return descriptors
