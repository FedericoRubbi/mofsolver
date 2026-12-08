# relabelling.py
"""Legal relabellings of a structure: exchanges of identical blocks and of identical explicit atoms, at most 128 (all
when there are fewer, the identity first)."""

import itertools
import math
import random

import numpy as np

from .roles import ROLE_BLOCK

CAP = 128


def exchangeable_groups(row: dict) -> list[list[int]]:
    """Nodes of the same linker type, or of the same role and element, in groups of at least two."""
    groups = {}
    for i in range(len(row["z"])):
        block = row["role"][i] == ROLE_BLOCK
        key = ("L", row["block_id"][i]) if block else ("R", int(row["role"][i]), int(row["z"][i]))
        groups.setdefault(key, []).append(i)
    return [group for group in groups.values() if len(group) > 1]


def legal_permutations(row: dict, cap: int = CAP, seed: int = 0) -> tuple[list[np.ndarray], dict]:
    """(candidates q [n] with q[slot] = source node, info), cached on the row; above `cap` permutations, cap - 1 random
    ones besides the identity."""
    if "_legal_permutations" in row:
        return row["_legal_permutations"]
    groups = exchangeable_groups(row)
    total = math.prod(math.factorial(len(g)) for g in groups) if groups else 1
    approximate = total > cap
    if not approximate:
        orders = itertools.product(*[list(itertools.permutations(range(len(g)))) for g in groups]) if groups else [()]
    else:
        rng = random.Random(seed)
        orders = [tuple(tuple(range(len(g))) for g in groups)]
        orders += [tuple(tuple(rng.sample(range(len(g)), len(g))) for g in groups) for _ in range(cap - 1)]
    candidates, seen = [], set()
    for order in orders:
        q = np.arange(len(row["z"]))
        for items, permutation in zip(groups, order, strict=True):
            for destination, source in enumerate(permutation):
                q[items[destination]] = items[source]
        if tuple(q) not in seen:
            seen.add(tuple(q))
            candidates.append(q)
    info = {"candidates": len(candidates), "approximate": approximate, "total_permutations": total}
    row["_legal_permutations"] = (candidates, info | {"groups": [len(g) for g in groups]})
    return row["_legal_permutations"]
