# canonical_form.py
"""Canonical identity of a linker type: nauty's canonical labelling of its element-coloured molecular graph."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import numpy as np

from mofsolver.core.graphs.coloured_graph import ColouredGraph

IDENTITY_VERSION = "identity_v1"
IDENTITY_LENGTH = 32  # hexadecimal digits of the identity


class CanonicalForm(NamedTuple):
    identity: str  # hash of the canonical graph
    canonical: dict  # {'z': elements in canonical order, 'edges': sorted (p, q) with p < q}
    inverse: np.ndarray  # [n] canonical position of every input vertex

    @classmethod
    def of(cls, atomic_numbers: Sequence[int], edges: Sequence[tuple[int, int]]) -> "CanonicalForm":
        """Identity = sha256(version | canonical elements | canonical edges | sha256(nauty certificate))[:32]."""
        atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64)  # [n]
        graph = ColouredGraph(atomic_numbers, edges)
        labelling = graph.canonical_labelling()  # [n]: input vertex at canonical position p
        inverse = np.empty(len(atomic_numbers), dtype=np.int64)
        inverse[labelling] = np.arange(len(atomic_numbers))
        elements = atomic_numbers[labelling].tolist()
        canonical_edges = sorted((int(min(inverse[i], inverse[j])), int(max(inverse[i], inverse[j]))) for i, j in edges)
        payload = b"|".join(
            [
                IDENTITY_VERSION.encode(),
                json.dumps(elements).encode(),
                json.dumps(canonical_edges).encode(),
                hashlib.sha256(graph.certificate()).hexdigest().encode(),
            ]
        )
        identity = hashlib.sha256(payload).hexdigest()[:IDENTITY_LENGTH]
        return cls(identity, dict(z=elements, edges=canonical_edges), inverse)

    @staticmethod
    def automorphisms(canonical: dict) -> tuple[list[np.ndarray], float, list[int]]:
        """Generators of the automorphism group on canonical positions, its order, and the orbit of every position."""
        return ColouredGraph(canonical["z"], canonical["edges"]).automorphisms()

    @classmethod
    def of_component(
        cls, atomic_numbers: Sequence[int], bonds: Iterable[tuple[int, int]], component: Sequence[int]
    ) -> "CanonicalForm":
        """Canonical form of the atoms `component` (sorted indices) of a structure; `inverse` is indexed by position in
        it."""
        local = {int(atom): k for k, atom in enumerate(component)}
        elements = np.asarray([atomic_numbers[atom] for atom in component], dtype=np.int64)
        edges = [(local[int(i)], local[int(j)]) for i, j in bonds if int(i) in local and int(j) in local]
        return cls.of(elements, edges)
