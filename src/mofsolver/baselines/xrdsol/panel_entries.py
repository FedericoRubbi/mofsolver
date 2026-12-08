# panel_entries.py
"""The test panels of XRDSol: the entries of its prepared database that are targets of a panel, in their true cell or
in the first cell MOFSolver selected for the target."""

import gzip
import pickle

import lmdb
import numpy as np
from pymatgen.core import Lattice

from mofsolver import paths
from mofsolver.evaluation.benchmark.benchmark_dataset import SPLIT_OF, BenchmarkDataset

from .released import lattice_params


def panel_entries(dataset: str, panel: str) -> list[dict]:
    """The entries of the prepared split whose record is a target of the panel, in database order."""
    targets = set(BenchmarkDataset(dataset).panel(panel))
    path = paths.DATA / f"baselines/xrdsol/{dataset}/{SPLIT_OF[panel]}.lmdb"
    environment, entries = lmdb.open(str(path), subdir=False, readonly=True, lock=False), []
    with environment.begin() as transaction:
        for key, value in transaction.cursor():
            entry = pickle.loads(gzip.decompress(value)) if len(key) == 4 else None
            if entry is not None and int(entry["src_index"]) in targets:
                entries.append(entry)
    return entries


def in_selected_cells(entries: list[dict], cells: dict, dataset: str) -> list[dict]:
    """The entries with the first cell MOFSolver selected for their target (entries without one are left out)."""
    out = []
    for entry in entries:
        selected = cells.get(str(int(entry["src_index"])), {}).get("cells", [])
        if not selected:
            continue
        matrix = Lattice.from_parameters(*selected[0]["conv" if dataset == "fairmof" else "cell"]).matrix  # [3, 3]
        lengths, angles = lattice_params(matrix)
        cell = {"lengths": lengths.astype(np.float32), "angles": angles.astype(np.float32)}
        out.append(entry | cell | {"lattice_matrix": matrix.astype(np.float32), "cell_source": "mofsolver"})
    return out
