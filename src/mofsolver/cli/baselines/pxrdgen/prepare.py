# prepare.py
"""Records -> dataset files of PXRDGen (pattern.dataset_entry): training structures of at most 256 atoms, 1,000
validation records, the 200 test targets.

    python -m mofsolver.cli.baselines.pxrdgen.prepare hmof|fairmof [--workers 16]
"""

import argparse
import json
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

import torch

from mofsolver import paths
from mofsolver.baselines.pxrdgen.pattern import dataset_entry
from mofsolver.baselines.pxrdgen.structures import structures
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--workers", type=int, default=16)
    arguments = parser.parse_args()
    out = Path(f"{paths.DATA}/baselines/pxrdgen/{arguments.dataset}")
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in ("test", "valid", "train"):
        if (out / f"{split}.pt").exists():
            continue
        items = list(structures(arguments.dataset, split))
        with Pool(arguments.workers) as pool:
            entries = pool.map(dataset_entry, items, chunksize=8)
        torch.save(entries, out / f"{split}.pt.tmp")
        os.replace(out / f"{split}.pt.tmp", out / f"{split}.pt")
        report[split] = len(entries)
        print(arguments.dataset, split, len(entries), flush=True)
    with open(out / "test_ids.json", "w") as handle:
        json.dump({"test_ids": BenchmarkDataset(arguments.dataset).panel("test")}, handle)
    print("done", report)


if __name__ == "__main__":
    main()
