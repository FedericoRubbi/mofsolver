# structures.py
"""The structures PXRDGen is trained, validated and tested on: the training structures of at most 256 atoms, 1,000
validation structures of at most 256 atoms (seed 0) and the deposited structures of the test panel."""

from collections.abc import Iterator

import lmdb
import numpy as np

from mofsolver import paths
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset

from ..training_set import MAX_TRAINING_ATOMS

VALIDATION = 1000


def geometry(record: dict) -> tuple:
    return (
        np.asarray(record["atom_type"]),
        np.asarray(record["lattice_matrix"], float),
        np.asarray(record["atom_frac_pos"], float),
    )


def structures(dataset: str, split: str) -> Iterator[tuple]:
    benchmark = BenchmarkDataset(dataset)
    if split == "train":
        yield from (geometry(record) for _, record in benchmark.training_records())
    elif split == "valid":
        count = lmdb.open(str(paths.records(dataset) / "val.lmdb"), subdir=False, readonly=True, lock=False).stat()[
            "entries"
        ]
        kept = 0
        for i in np.random.default_rng(0).permutation(count):
            record = benchmark.record("val", int(i))
            if len(record["atom_type"]) <= MAX_TRAINING_ATOMS:
                kept += 1
                yield geometry(record)
            if kept == VALIDATION:
                break
    else:
        for target in benchmark.panel("test"):
            reference = benchmark.reference("test", target)
            yield reference.atomic_numbers, reference.lattice, reference.fractional
