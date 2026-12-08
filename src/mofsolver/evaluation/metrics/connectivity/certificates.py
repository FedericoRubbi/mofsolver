# certificates.py
"""Certificates of the coarse bond graphs of the candidates of one method and stage, and their topological novelty:
a candidate is novel when no training structure of the same reduced formula (the formula of the deposited structure
when the candidate has its composition) has its certificate. The certificates of the training structures are cached in
<dataset>/novelty/train_connectivity.pkl.gz."""

import gzip
import pickle
from collections.abc import Sequence
from multiprocessing import Pool

import numpy as np

from mofsolver import paths
from mofsolver.evaluation.benchmark.benchmark_dataset import SPLIT_OF, BenchmarkDataset
from mofsolver.evaluation.benchmark.candidate_structure import CandidateStructure
from mofsolver.evaluation.metrics.structure.novelty_index import NoveltyIndex
from mofsolver.utils.io.candidate_file import CandidateFile
from mofsolver.utils.io.result_files import ResultFiles

from .coarse_bond_graph import CoarseBondGraph

ERROR_LENGTH = 60


class Certificates:
    def __init__(self, dataset: str, panel: str, method: str, stage: str) -> None:
        self.dataset, self.panel, self.method, self.stage = dataset, panel, method, stage
        self.files = ResultFiles(dataset, panel, method, stage)

    @staticmethod
    def certificate(
        atomic_numbers: Sequence[int], lattice: np.ndarray, fractional: np.ndarray
    ) -> tuple[int | None, str | None]:
        """(graph certificate, None), or (None, the reason why the structure has no coarse graph)."""
        structure = CandidateStructure(atomic_numbers, lattice, fractional)
        if not structure.has_plausible_cell():
            return None, "degenerate_cell"
        try:
            return int(CoarseBondGraph(structure.atomic_numbers, *structure.right_handed()).graph_cert), None
        except Exception as error:  # noqa: BLE001
            return None, str(error)[:ERROR_LENGTH]

    @staticmethod
    def of_slot(slot: dict) -> dict:
        if slot["z"] is None:
            return dict(target=slot["target"], k=slot["k"], cert=None, err="missing")
        value, error = Certificates.certificate(slot["z"], slot["lat"], slot["frac"])
        formula = CandidateStructure.reduced_formula(slot["z"])
        return dict(target=slot["target"], k=slot["k"], cert=value, err=error, formula=formula)

    @staticmethod
    def of_training(item: tuple) -> tuple[int, int | None]:
        index, z, lattice, fractional = item
        return index, Certificates.certificate(z, lattice, fractional)[0]

    def results(self, workers: int) -> tuple[list[dict], int]:
        """(one row per slot {target, k, cert, err, formula, novel_topo}, number of training certificates computed)."""
        slots = CandidateFile(self.dataset, self.panel, self.method, self.stage).read()
        split, scores = SPLIT_OF.get(self.panel, self.panel), self.files.by_slot("scores")
        dataset = BenchmarkDataset(self.dataset)
        reference_formula = {
            t: CandidateStructure.reduced_formula(dataset.reference(split, t).atomic_numbers)
            for t in {slot["target"] for slot in slots}
        }
        cache_path = paths.DATA / f"{self.dataset}/novelty/train_connectivity.pkl.gz"
        with Pool(workers) as pool:
            results = pool.map(Certificates.of_slot, slots, chunksize=4)
            for result in results:  # the formula rule of geometric novelty
                same = scores.get((result["target"], result["k"]), {}).get("same_composition", False)
                result["formula"] = reference_formula[result["target"]] if same else result.get("formula")
            index = NoveltyIndex.of(self.dataset)
            cache = pickle.loads(gzip.decompress(cache_path.read_bytes())) if cache_path.exists() else {}
            formulas = {r["formula"] for r in results if r["cert"] is not None}
            todo = [item for f in formulas for item in index.get(f, []) if item[0] not in cache]
            for i, value in pool.imap_unordered(Certificates.of_training, todo, chunksize=4):
                cache[i] = value
            if todo:
                cache_path.write_bytes(gzip.compress(pickle.dumps(cache)))
        training = {
            f: {cache[item[0]] for item in index.get(f, []) if cache.get(item[0]) is not None}
            for f in {r["formula"] for r in results}
        }
        for result in results:
            seen = training.get(result["formula"], set())
            result["novel_topo"] = result["cert"] is not None and result["cert"] not in seen
        return results, len(todo)
