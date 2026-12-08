# lattice_sources.py
"""Table of the candidate sources (thesis, Section 'Lattice prediction'): correct lattice of the selected candidate, of
the best candidate, and indices recovered, per row and for the whole pool.

    python -m mofsolver.cli.report.lattice_sources --split val [--rows-dir <dir>]
"""

import argparse

import numpy as np

from mofsolver.core.lattice.indexing.candidate_pool import CandidatePool
from mofsolver.evaluation.metrics.lattice.list_summary import summarise

ROWS = ("lists", "lists_relabelled", "lists_edited", "more_lists", "more_lists_edited", "ddpm_alone", "mdlm_alone")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val")
    parser.add_argument("--rows-dir", default=None)
    args = parser.parse_args()
    candidate_pool = CandidatePool(args.rows_dir)
    pool = candidate_pool.pool(args.split)
    columns = (
        "candidates",
        "number",
        "correct lattice (%)",
        "correct lattice among the candidates (%)",
        "indices recovered (%)",
    )
    header = "| " + " | ".join(columns) + " |"
    print(f"{args.split}: {len(pool)} patterns\n\n{header}\n|---|---:|---:|---:|---:|")
    tables = [(name, candidate_pool.row(name, args.split)) for name in ROWS] + [("all candidates", pool)]
    for name, rows in tables:
        structures = sorted(rows)
        selected = summarise([CandidatePool.selected(rows[s]) for s in structures])
        best = summarise([max(rows[s], key=lambda c: (c["inv_tp_true"], c["lat_ok"])) for s in structures])
        size = np.mean([len(rows[s]) for s in structures])
        print(
            f"| {name} | {size:.0f} | {selected['lat_ok']:.2f} | {best['lat_ok']:.2f} | {selected['inv_hkl_rec']:.2f} |"
        )


if __name__ == "__main__":
    main()
