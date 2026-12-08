# target_positions.py
"""Positions in a test LMDB of XtalNet of the structures to sample: a seeded choice (optionally of the structures
whose elements the released atom-type embedding knows, or a stored list), or the targets of a benchmark panel."""

import json

import numpy as np

from .sampling import HMOF_ELEMENTS


class TargetPositions:
    @staticmethod
    def chosen(
        dataset: object, count: int, seed: int, in_vocabulary: bool, index_file: str | None
    ) -> tuple[np.ndarray, int | None]:
        """(sorted positions, number of structures of hMOF elements when in_vocabulary, else None)."""
        pool, known = np.arange(len(dataset)), None
        if in_vocabulary:
            pool = np.array([i for i in pool if {int(v) for v in dataset.cached_data[i]["atom_type"]} <= HMOF_ELEMENTS])
            known = len(pool)
        if index_file:
            with open(index_file) as handle:
                chosen = np.asarray(json.load(handle)["new"], dtype=np.int64)
        else:
            chosen = pool[np.random.default_rng(seed).permutation(len(pool))[:count]]
        return np.sort(chosen), known

    @staticmethod
    def of_panel(dataset: object, panel: str) -> tuple[np.ndarray, list[int]]:
        """(sorted positions of the panel targets in the LMDB, the targets missing from it)."""
        position = {int(record["id"]): i for i, record in enumerate(dataset.cached_data)}
        with open(panel) as handle:
            wanted = [int(target) for target in json.load(handle)["idx"]]
        missing = [target for target in wanted if target not in position]
        found = sorted(position[target] for target in wanted if target in position)
        return np.asarray(found, dtype=np.int64), missing
