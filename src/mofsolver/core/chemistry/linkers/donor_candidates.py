# donor_candidates.py
"""Candidate donor atoms of a linker type, their automorphisms and their graph relations (thesis, Section
'Representation')."""

import networkx as nx
import numpy as np

from mofsolver.core.chemistry.elements import CARBON, HYDROGEN
from mofsolver.core.graphs.induced_permutation_group import InducedPermutationGroup

from .canonical_form import CanonicalForm
from .linker_graph import LinkerGraph

MAX_CARBON_HEAVY_DEGREE = 2


class DonorCandidates:
    """Candidates: every heteroatom other than H, and every carbon without hydrogen and with at most two heavy
    neighbours, in canonical order. Channel ranks 0..K-2 are the candidates, rank K-1 the wildcard."""

    def __init__(self, graph: LinkerGraph) -> None:
        self.graph = graph
        self.positions = [position for position in range(len(graph.atomic_numbers)) if self._is_candidate(position)]

    def _is_candidate(self, position: int) -> bool:
        element = self.graph.atomic_numbers[position]
        if element == HYDROGEN:
            return False
        if element != CARBON:
            return True
        hydrogens, heavy = self.graph.hydrogen_count(position), self.graph.heavy_degree(position)
        return hydrogens == 0 and heavy <= MAX_CARBON_HEAVY_DEGREE

    @classmethod
    def type_record(cls, identity: str, canonical: dict) -> dict:
        """Registry payload of a type: candidates, K, automorphisms induced on the ranks (the wildcard is fixed),
        orbits."""
        candidates = cls(LinkerGraph(canonical["z"], canonical["edges"])).positions
        generators, order, orbits = CanonicalForm.automorphisms(canonical)
        group = InducedPermutationGroup(generators, candidates)
        wildcard = len(candidates)
        heavy = [position for position, z in enumerate(canonical["z"]) if z != HYDROGEN]
        return dict(
            id=identity,
            cand=candidates,
            K=wildcard + 1,
            n_atoms=len(canonical["z"]),
            n_heavy=len(heavy),
            heavy=heavy,
            aut=[np.concatenate([p, [wildcard]]).tolist() for p in group.permutations],
            aut_approx=bool(group.approximate),
            aut_order=order,
            orbit=[int(o) for o in orbits],
        )

    @staticmethod
    def relations(type_record: dict, max_distance: int = 6) -> np.ndarray:
        """[K, K] int8 relation class of two channel ranks: 0 the same rank, 1..max_distance their graph distance,
        max_distance + 1 farther or disconnected, max_distance + 2 when the wildcard is involved (an attention bias of
        the channel decoder)."""
        graph = LinkerGraph.of_type(type_record).graph
        candidates = [int(c) for c in type_record["cand"]]
        k = len(candidates) + 1
        relation = np.full((k, k), max_distance + 2, np.int8)  # [K, K]
        for a, source in enumerate(candidates):
            distance = nx.single_source_shortest_path_length(graph, source, cutoff=max_distance)
            for b, target in enumerate(candidates):
                relation[a, b] = 0 if a == b else distance.get(target, max_distance + 1)
        return relation
