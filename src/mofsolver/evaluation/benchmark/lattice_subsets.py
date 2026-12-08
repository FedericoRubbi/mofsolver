# lattice_subsets.py
"""Subsets of the feature files of the lattice stage: the rows of the chosen structures kept, the full arrays moved to
<name>.full.npz once."""

import shutil
from pathlib import Path

import numpy as np

from mofsolver import paths
from mofsolver.utils.io.record_store import RecordStore


def filenames(split: str, indices: list[int]) -> set[str]:
    store = RecordStore(split, paths.records("hmof"))
    return {str(store.read(int(i))["filename"]) for i in indices}


def cut(path: Path, keep: set[str]) -> tuple[int, int]:
    """Keeps the rows of the structures in `keep` (the full arrays move to <name>.full.npz once); -> (kept, all)."""
    full = path.with_name(path.stem + ".full.npz")
    if not full.exists():
        shutil.move(path, full)
    arrays = dict(np.load(full, allow_pickle=False))
    ids = np.asarray(arrays["ids"]).astype(str)
    rows, count = np.isin(ids, sorted(keep)), len(ids)
    per_row = {k: v[rows] if getattr(v, "ndim", 0) >= 1 and len(v) == count else v for k, v in arrays.items()}
    np.savez(path, **per_row)
    return int(rows.sum()), count
