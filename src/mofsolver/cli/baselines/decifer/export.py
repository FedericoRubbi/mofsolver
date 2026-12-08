# export.py
"""Records -> CIF files in the layout deCIFer's own preparation reads, one folder per split: training structures of at
most 256 atoms, 1,000 validation records, the 200 test targets.

    python -m mofsolver.cli.baselines.decifer.export hmof|fairmof
"""

import sys
from pathlib import Path

import numpy as np

from mofsolver import paths
from mofsolver.baselines.decifer.cif_export import export_split
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.utils.io.record_store import RecordStore

VALIDATION = 1000


def main() -> None:
    dataset = sys.argv[1]
    out = Path(f"{paths.DATA}/baselines/decifer/{dataset}")
    count = len(RecordStore("val", paths.records(dataset)))
    for split, keys in (
        ("train", None),
        ("val", np.random.default_rng(0).permutation(count)[:VALIDATION].tolist()),
        ("test", BenchmarkDataset(dataset).panel("test")),
    ):
        print(split, export_split(dataset, split, keys, out), flush=True)


if __name__ == "__main__":
    main()
