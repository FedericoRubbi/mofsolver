# induced_permutation_group.py
"""Permutations induced on a subset of positions by an automorphism group given by its generators."""

from collections.abc import Sequence

import numpy as np

MAX_ELEMENTS = 128


class InducedPermutationGroup:
    """Every automorphism maps the subset onto itself; a permutation is written on the ranks 0..K-1 of the subset.

    The group is the closure of the induced generators, enumerated depth-first up to `cap` elements; beyond the cap the
    enumeration stops and the group is flagged `approximate`. The identity comes first.
    """

    def __init__(self, generators: Sequence[np.ndarray], positions: Sequence[int], cap: int = MAX_ELEMENTS) -> None:
        positions = [int(position) for position in positions]
        rank = {position: k for k, position in enumerate(positions)}
        identity = tuple(range(len(positions)))
        induced = [tuple(rank[int(generator[p])] for p in positions) for generator in generators]
        induced = [permutation for permutation in induced if permutation != identity]
        self.approximate = False
        if not induced:
            self.permutations = [np.arange(len(positions), dtype=np.int64)]
            return
        seen = {identity}
        stack = [identity]
        while stack and not self.approximate:
            current = stack.pop()
            for generator in induced:
                composed = tuple(generator[c] for c in current)
                if composed in seen:
                    continue
                if len(seen) >= cap:
                    self.approximate = True
                    break
                seen.add(composed)
                stack.append(composed)
        others = [np.asarray(permutation, dtype=np.int64) for permutation in seen if permutation != identity]
        self.permutations = [np.asarray(identity, dtype=np.int64), *others]
