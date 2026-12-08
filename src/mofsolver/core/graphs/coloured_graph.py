# coloured_graph.py
"""Undirected graph with node labels, for canonical labelling, certificates and automorphisms with nauty."""

import hashlib
from collections.abc import Hashable, Iterable, Sequence

import numpy as np
import pynauty

HASH_BYTES = 8


class ColouredGraph:
    """Nodes 0..n-1 coloured by their label; the colour classes are passed to nauty in increasing label order."""

    def __init__(self, labels: Sequence[Hashable], edges: Iterable[tuple[int, int]]) -> None:
        labels = [label.item() if isinstance(label, np.generic) else label for label in labels]
        adjacency: dict[int, list[int]] = {node: [] for node in range(len(labels))}
        for i, j in edges:
            adjacency[int(i)].append(int(j))
            adjacency[int(j)].append(int(i))
        self.keys = sorted(set(labels))
        self.colours = [{node for node, label in enumerate(labels) if label == key} for key in self.keys]
        colouring = self.colours if len(self.colours) > 1 else []
        self.graph = pynauty.Graph(len(labels), adjacency_dict=adjacency, vertex_coloring=colouring)

    def canonical_labelling(self) -> np.ndarray:
        """lab[p] = node placed at canonical position p."""
        return np.asarray(pynauty.canon_label(self.graph), dtype=np.int64)

    def certificate(self) -> bytes:
        return pynauty.certificate(self.graph)

    def certificate_hash(self) -> int:
        """64-bit hash of the certificate (equal for isomorphic graphs with the same colour partition)."""
        return int.from_bytes(hashlib.sha256(str(self.certificate()).encode()).digest()[:HASH_BYTES], "little")

    def labelled_hash(self) -> int:
        """64-bit hash identifying the labelled graph up to isomorphism. nauty's certificate is canonical given the
        colour partition but does not encode the colour values, so the sorted labels and class sizes are hashed with
        it."""
        payload = (
            str(self.certificate()).encode() + repr(self.keys).encode() + repr([len(c) for c in self.colours]).encode()
        )
        return int.from_bytes(hashlib.sha256(payload).digest()[:HASH_BYTES], "little")

    def automorphisms(self) -> tuple[list[np.ndarray], float, list[int]]:
        """(generators of the automorphism group as node permutations, group order, orbit of every node)."""
        generators, mantissa, exponent, orbits, _ = pynauty.autgrp(self.graph)
        order = float(mantissa) * 10.0 ** int(exponent)
        return [np.asarray(generator, dtype=np.int64) for generator in generators], order, list(orbits)
