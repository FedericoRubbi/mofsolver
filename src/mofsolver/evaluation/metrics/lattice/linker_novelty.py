# linker_novelty.py
"""Strata of structures by how many of their linkers occur in the training split: they separate the memorisation of
linkers from generalisation by similarity (36 % of the Fair-MOF test structures have a linker set that occurs in
training)."""

import numpy as np

NONE_SEEN, SOME_SEEN, ALL_SEEN, NO_LINKERS = 0, 1, 2, 3


def linker_rows(slots: dict) -> list[list[int]]:
    """The linker rows of every structure of a lig/<dataset>_<split>.npz table."""
    ids, counts = np.asarray(slots["lig_ids"]), np.asarray(slots["n_lig"])
    return [[int(j) for j in row[: int(count)] if j >= 0] for row, count in zip(ids, counts, strict=True)]


def linker_novelty(training: dict, evaluated: dict) -> tuple[np.ndarray, np.ndarray]:
    """(stratum per structure, whether its linker set equals that of a training structure)."""
    training_rows = linker_rows(training)
    seen = {j for row in training_rows for j in row}
    training_sets = {frozenset(row) for row in training_rows}
    rows = linker_rows(evaluated)
    stratum = np.zeros(len(rows), dtype=np.int64)
    exact = np.zeros(len(rows), dtype=bool)
    for i, row in enumerate(rows):
        if not row:
            stratum[i] = NO_LINKERS
            continue
        fraction = sum(1 for j in row if j in seen) / len(row)
        stratum[i] = ALL_SEEN if fraction == 1.0 else (NONE_SEEN if fraction == 0.0 else SOME_SEEN)
        exact[i] = frozenset(row) in training_sets
    return stratum, exact
