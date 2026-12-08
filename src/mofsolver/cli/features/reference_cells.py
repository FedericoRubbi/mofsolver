# reference_cells.py
"""Centring index and primitive lattice of every reference structure (spglib, symprec 0.1), used by the lattice
criterion.

python -m mofsolver.cli.features.reference_cells val test
-> idx/nc_spglib_<split>.json   {name: N_stored / N_primitive}
   idx/prim_spglib_<split>.npz  ids, C: integer C with h_stored = C h_primitive (C = A_stored A_primitive^-1)
"""

import json
import sys
from multiprocessing import Pool

import numpy as np

from mofsolver import paths
from mofsolver.core.lattice.reference_lattices import ReferenceLattices
from mofsolver.utils.io.record_store import RecordStore

WORKERS, CHUNK = 16, 32


def main() -> None:
    directory = paths.lattice() / "idx"
    for split in sys.argv[1:] or ["val", "test"]:
        with RecordStore(split, paths.records()).environment.begin() as transaction:
            values = [value for _, value in transaction.cursor()]
        with Pool(WORKERS) as pool:
            centrings = dict(pool.map(ReferenceLattices.centring, values, chunksize=CHUNK))
            changes = pool.map(ReferenceLattices.primitive_change, values, chunksize=CHUNK)
        (directory / f"nc_spglib_{split}.json").write_text(json.dumps(centrings))
        print(split, len(centrings), {k: list(centrings.values()).count(k) for k in set(centrings.values())})
        found = [(name, change) for name, change in changes if change is not None]
        stacked = np.stack([change for _, change in found])
        np.savez(directory / f"prim_spglib_{split}.npz", ids=np.array([name for name, _ in found]), C=stacked)
        determinants = np.abs(np.rint(np.linalg.det(stacked.astype(float)))).astype(int)
        print(
            split,
            len(changes),
            "ok",
            len(found),
            "det counts",
            dict(zip(*np.unique(determinants, return_counts=True), strict=True)),
        )


if __name__ == "__main__":
    main()
