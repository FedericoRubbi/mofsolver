# cif_export.py
"""Records as CIF files in the layout deCIFer's own preparation reads: <out>/<split>/raw/<dataset>-<split>-<key>.cif,
structures of at most 256 atoms only."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

from mofsolver import paths
from mofsolver.utils.io.record_store import RecordStore

from ..training_set import MAX_TRAINING_ATOMS


def export_split(dataset: str, split: str, keys: Iterable[int] | None, out: Path) -> int:
    """CIFs <dataset>-<split>-<key>.cif of the given records (all when keys is None) of at most 256 atoms."""
    directory = out / split / "raw"
    directory.mkdir(parents=True, exist_ok=True)
    store, written = RecordStore(split, paths.records(dataset)), 0
    for key, record in store.iterate() if keys is None else ((key, store.read(key)) for key in keys):
        if len(record["atom_type"]) > MAX_TRAINING_ATOMS:
            continue
        lattice = Lattice(np.asarray(record["lattice_matrix"], float))
        structure = Structure(
            lattice, [int(z) for z in record["atom_type"]], np.asarray(record["atom_frac_pos"], float) % 1.0
        )
        CifWriter(structure).write_file(str(directory / f"{dataset}-{split}-{key}.cif"))
        written += 1
    return written
