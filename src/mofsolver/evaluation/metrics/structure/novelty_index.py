# novelty_index.py
"""Training structures of at most 256 atoms grouped by reduced formula, the reference set of the novelty criterion."""

import gzip
import pickle
from collections import defaultdict

import numpy as np

from mofsolver import paths
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.evaluation.benchmark.candidate_structure import CandidateStructure

TrainingStructure = tuple[
    int, np.ndarray, np.ndarray, np.ndarray
]  # (index, z int16, lattice float32, fractional float32)


class NoveltyIndex:
    """Built once per dataset into <dataset>/novelty/train_by_formula.pkl.gz and kept in memory."""

    _loaded: dict[str, dict[str, list[TrainingStructure]]] = {}

    @classmethod
    def of(cls, dataset: str) -> dict[str, list[TrainingStructure]]:
        if dataset not in cls._loaded:
            path = paths.DATA / f"{dataset}/novelty/train_by_formula.pkl.gz"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(gzip.compress(pickle.dumps(cls._build(dataset))))
            cls._loaded[dataset] = pickle.loads(gzip.decompress(path.read_bytes()))
        return cls._loaded[dataset]

    @staticmethod
    def _build(dataset: str) -> dict[str, list[TrainingStructure]]:
        index = defaultdict(list)
        for i, record in BenchmarkDataset(dataset).training_records():
            z = np.asarray(record["atom_type"], np.int16)
            index[CandidateStructure.reduced_formula(z)].append(
                (
                    i,
                    z,
                    np.asarray(record["lattice_matrix"], np.float32),
                    np.asarray(record["atom_frac_pos"], np.float32),
                )
            )
        return dict(index)
