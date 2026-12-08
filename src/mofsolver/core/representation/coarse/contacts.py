# contacts.py
"""Coarse adjacency, the metal-block channels and the masks of the pairs the denoiser may change."""

import numpy as np

from .roles import ROLE_BLOCK, ROLE_INORGANIC, ROLE_METAL


def contacts(
    pairs: list[tuple[int, int]], node_of: np.ndarray, role: np.ndarray, candidates: list, channel_counts: np.ndarray
) -> tuple[np.ndarray, set, set, list]:
    """(adjacency [n, n] int8, channels {(metal, block, rank)}, wildcard pairs, pairs reached through the wildcard
    only): a metal-block bond through candidate donor k is channel k, through any other atom the wildcard K - 1. The
    block adjacency is the OR of its channels."""
    count = len(role)
    adjacency = np.zeros((count, count), np.int8)
    channels, wildcard_pairs = set(), set()
    for i, j in pairs:
        u, v = int(node_of[i]), int(node_of[j])
        if u == v:
            continue
        adjacency[u, v] = adjacency[v, u] = 1
        for atom, other in ((i, j), (j, i)):
            if role[node_of[other]] == ROLE_METAL and role[node_of[atom]] == ROLE_BLOCK:
                block, metal = int(node_of[atom]), int(node_of[other])
                rank = np.where(candidates[block] == atom)[0]
                channels.add((metal, block, int(rank[0]) if len(rank) else channel_counts[block] - 1))
                if not len(rank):
                    wildcard_pairs.add((metal, block))
    wildcard_only = [
        pair
        for pair in wildcard_pairs
        if not any(c[:2] == pair and c[2] < channel_counts[pair[1]] - 1 for c in channels)
    ]
    assert all(adjacency[metal, block] == 1 for metal, block, _ in channels)
    return adjacency, channels, wildcard_pairs, wildcard_only


def pair_masks(role: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fixed, free, metal-block) [n, n] bool: pairs among blocks and between blocks and inorganic atoms are fixed (no
    bond), so is the diagonal; the others are free."""
    count = len(role)
    fixed = np.eye(count, dtype=bool)
    blocks, inorganic = np.where(role == ROLE_BLOCK)[0], np.where(role == ROLE_INORGANIC)[0]
    fixed[np.ix_(blocks, blocks)] = True
    fixed[np.ix_(blocks, inorganic)] = True
    fixed[np.ix_(inorganic, blocks)] = True
    free = ~fixed
    np.fill_diagonal(free, False)
    metal_block = np.zeros((count, count), bool)
    for metal in np.where(role == ROLE_METAL)[0]:
        metal_block[metal, blocks] = True
        metal_block[blocks, metal] = True
    return fixed, free, metal_block
