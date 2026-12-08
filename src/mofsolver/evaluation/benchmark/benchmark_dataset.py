# benchmark_dataset.py
"""Records, panels and references of a benchmark dataset. A target is identified by its index in the test split."""

import gzip
import json
import pickle
from collections.abc import Iterator
from functools import lru_cache

import numpy as np

from mofsolver import paths
from mofsolver.utils.io.record_store import RecordStore

from .reference_structure import ReferenceStructure

DATASETS = ("fairmof", "hmof")
SPLIT_OF = {"test": "test", "val_dev": "val", "val_tune": "val"}  # panel -> split
KEY_BYTES = 4


class BenchmarkDataset:
    """The Fair-MOF panels are private (Fair-MOF is not distributed) and are read from the dataset directory."""

    def __init__(self, dataset: str) -> None:
        assert dataset in DATASETS
        self.dataset = dataset

    def panel(self, name: str) -> list[int]:
        if self.dataset == "hmof":
            assert name == "test"
            path = paths.PANELS / "hmof_test.json"
        else:
            path = paths.DATA / f"fairmof/panels/{name}.json"
        return [int(i) for i in json.loads(path.read_text())["idx"]]

    def record(self, split: str, index: int) -> dict:
        return _store(self.dataset, split).read(index)

    def reference(self, split: str, index: int) -> ReferenceStructure:
        record = self.record(split, index)
        reference = ReferenceStructure(
            atomic_numbers=np.asarray(record["atom_type"], np.int64),
            lattice=np.asarray(record["lattice_matrix"], np.float64),
            fractional=np.asarray(record["atom_frac_pos"], np.float64) % 1.0,
            two_theta=np.asarray(record["x"], np.float64),
            intensity=np.asarray(record["y"], np.float64),
            name=str(record["filename"]),
        )
        assert reference.lattice.shape == (3, 3) and reference.fractional.shape == (len(reference.atomic_numbers), 3)
        return reference

    def training_records(self, max_atoms: int = 256) -> Iterator[tuple[int, dict]]:
        """(index, record) of the training structures with at most `max_atoms` atoms."""
        with _store(self.dataset, "train").environment.begin() as transaction:
            for key, value in transaction.cursor():
                if len(key) != KEY_BYTES:
                    continue
                record = pickle.loads(gzip.decompress(value))
                if len(record["atom_type"]) <= max_atoms:
                    yield int.from_bytes(key, "big"), record


@lru_cache(maxsize=8)
def _store(dataset: str, split: str) -> RecordStore:
    return RecordStore(split, paths.records(dataset))
