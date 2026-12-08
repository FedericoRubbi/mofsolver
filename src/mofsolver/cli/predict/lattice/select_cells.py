# select_cells.py
"""Cells selected by the figure of merit for the targets of a panel (and the next ones, as a diagnostic), de-duplicated,
with the conventional cell of their own Bravais lattice.

    python -m mofsolver.cli.predict.lattice.select_cells --panel panels/hmof_test.json --split test --symprec 0.05 \\
        --out cells.json
"""

import argparse
import json

import numpy as np
from pymatgen.core import Lattice

from mofsolver import paths
from mofsolver.core.lattice.indexing.candidate_pool import CandidatePool
from mofsolver.core.lattice.indexing.cell_selection import CellSelection
from mofsolver.utils.io.record_store import RecordStore

SAME_VOLUME = 0.03  # relative
RANKS = (1, 2, 3, 5, 10)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--symprec", type=float, default=0.1)
    parser.add_argument(
        "--rows-dir", default=None, help="folder of the pool rows (default: runs/eval of the lattice stage)"
    )
    return parser.parse_args()


def main() -> None:
    args = arguments()
    with open(args.panel) as handle:
        panel = json.load(handle)
    store = RecordStore(args.split, paths.records())
    pool = CandidatePool(args.rows_dir).pool(args.split)
    selection = CellSelection(args.symprec, args.top)
    out = {}
    stats = dict(
        n=0, missing=0, lat_at=dict.fromkeys(RANKS, 0), conv_vol_ok_given_lat_ok=[0, 0], true_conv_vol_ok=0, centred=0
    )
    for index in panel["idx"]:
        record = store.read(int(index))
        identity = str(record["filename"])
        stats["n"] += 1
        volume = abs(np.linalg.det(np.asarray(record["lattice_matrix"], float)))
        true_conventional, true_points = selection.conventional([float(x) for x in record["parameters"]])
        stats["true_conv_vol_ok"] += int(
            abs(Lattice.from_parameters(*true_conventional).volume - volume) / volume < SAME_VOLUME
        )
        if identity not in pool:
            stats["missing"] += 1
            out[str(index)] = dict(sid=identity, cells=[])
            continue
        cells = selection.select(pool[identity], volume)
        out[str(index)] = dict(sid=identity, V_cif=float(volume), cells=cells)
        for rank in stats["lat_at"]:
            stats["lat_at"][rank] += int(any(c["lat_ok"] for c in cells[:rank]))
        if cells and cells[0]["lat_ok"]:
            stats["conv_vol_ok_given_lat_ok"][1] += 1
            stats["conv_vol_ok_given_lat_ok"][0] += int(abs(cells[0]["conv_vol_ratio"] - 1) < SAME_VOLUME)
        stats["centred"] += int(record["atoms_num"] != len(record["atom_type"]) or true_points > 1)
    with open(args.out, "w") as handle:
        json.dump(dict(panel=args.panel, split=args.split, symprec=args.symprec, stats=stats, targets=out), handle)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
