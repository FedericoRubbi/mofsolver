# decorations.py
"""Periodic decorations of a coarse structure: the shifts of its ordinary bonds (pairs of explicit nodes), of its
attachments (metal, block, candidate rank) and of the bonds to a block atom that is not a candidate (metal, block,
atom: the wildcard), each a sorted list of integer shift vectors."""

import collections
from typing import NamedTuple

import numpy as np

from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.crystal.periodic.edge import PeriodicEdge
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL

NO_SHIFT = (0, 0, 0)


class Decorations(NamedTuple):
    ordinary: dict  # (u, v) -> shifts
    attach: dict  # (metal, block, rank) -> shifts
    wildcard: dict  # (metal, block, atom of the block) -> shifts

    @classmethod
    def of_reference(
        cls,
        row: dict,
        edges: list,
        translations: np.ndarray,
        node_of_atom: np.ndarray,
        position_in_node: np.ndarray,
        registry: LinkerRegistry,
    ) -> "Decorations":
        """From the bonds of the record (record atom order) and the translations g [N, 3] that unwrap every ligand."""
        role = row["role"]
        groups = {"ordinary": collections.defaultdict(set), "attach": collections.defaultdict(set)}
        groups["wildcard"] = collections.defaultdict(set)
        internal_shifts = 0
        for i, j, shift in edges:
            shift = tuple(int(v) for v in np.asarray(shift) + translations[i] - translations[j])
            u, v = int(node_of_atom[i]), int(node_of_atom[j])
            if role[u] == ROLE_BLOCK and role[v] == ROLE_BLOCK:
                if u != v:
                    raise AssertionError("block-block bond")
                internal_shifts += any(shift)
                continue
            if role[u] != ROLE_BLOCK and role[v] != ROLE_BLOCK:
                first, second, canonical = PeriodicEdge.of(u, v, shift).canonical()
                groups["ordinary"][(first, second)].add(canonical)
                continue
            if role[u] == ROLE_BLOCK:  # orient metal -> ligand
                u, v, j, shift = v, u, i, tuple(-x for x in shift)
            if role[u] != ROLE_METAL:
                raise AssertionError("inorganic-block bond")
            atom, candidates = int(position_in_node[j]), list(registry.types[row["block_id"][v]]["cand"])
            if atom in candidates:
                groups["attach"][(u, v, candidates.index(atom))].add(shift)
            else:
                groups["wildcard"][(u, v, atom)].add(shift)
        if internal_shifts:
            raise AssertionError(f"{internal_shifts} internal ligand bonds with non-zero shift after unwrapping")
        return cls(**{kind: {key: sorted(shifts) for key, shifts in group.items()} for kind, group in groups.items()})

    @classmethod
    def of_graph(cls, row: dict, adjacency: np.ndarray, channels: np.ndarray) -> tuple["Decorations", str | None]:
        """From a generated connectivity (coarse adjacency [n, n], channels [n, n, K]), every bond in the home cell. A
        channel through the wildcard names no atom: the graph is unsupported."""
        role, counts = np.asarray(row["role"]), np.asarray(row["block_K"])
        n = len(role)
        assert adjacency.shape == (n, n) and channels.shape[:2] == (n, n)
        explicit = [u for u in range(n) if role[u] != ROLE_BLOCK]
        ordinary = {(a, b): [NO_SHIFT] for a in explicit for b in explicit if a < b and adjacency[a, b] == 1}
        attach, wildcard = {}, 0
        for metal in np.where(role == ROLE_METAL)[0]:
            for block in np.where(role == ROLE_BLOCK)[0]:
                for rank in range(int(counts[block])):
                    if channels[metal, block, rank] != 1:
                        continue
                    if rank == int(counts[block]) - 1:
                        wildcard += 1
                    else:
                        attach[(int(metal), int(block), rank)] = [NO_SHIFT]
        return cls(ordinary, attach, {}), ("unsupported_wildcard" if wildcard else None)

    def atom_bonds(self, row: dict, offsets: list[int], registry: LinkerRegistry) -> list[tuple[int, int, list]]:
        """(atom i, atom j, shifts) of every decoration in expansion order: ordinary, attachments, wildcard bonds."""
        types, nodes = registry.types, zip(row["role"], row["block_id"], strict=True)
        candidates = [types[t]["cand"] if role == ROLE_BLOCK else None for role, t in nodes]
        bonds = [(offsets[u], offsets[v], shifts) for (u, v), shifts in self.ordinary.items()]
        bonds += [(offsets[m], offsets[b] + candidates[b][k], shifts) for (m, b, k), shifts in self.attach.items()]
        return bonds + [(offsets[m], offsets[b] + int(p), shifts) for (m, b, p), shifts in self.wildcard.items()]
