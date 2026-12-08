# reference_rows.py
"""Calibration rows of the evaluator: the deposited structures as candidates (every criterion must pass), and random
atoms in the deposited cell (all but the lattice must fail).

    python scripts/python/diagnostics/reference_rows.py <dataset> <panel>
"""

import sys

import numpy as np

from mofsolver.evaluation.benchmark.benchmark_dataset import SPLIT_OF, BenchmarkDataset
from mofsolver.utils.io.candidate_file import CandidateFile


def main() -> None:
    dataset, panel = sys.argv[1], sys.argv[2]
    benchmark, rng = BenchmarkDataset(dataset), np.random.default_rng(0)
    deposited, random = [], []
    for target in benchmark.panel(panel):
        reference = benchmark.reference(SPLIT_OF[panel], target)
        slot = {"target": target, "k": 0, "z": reference.atomic_numbers, "lat": reference.lattice}
        deposited.append(slot | {"frac": reference.fractional})
        random.append(slot | {"frac": rng.random(reference.fractional.shape)})
    written = (
        CandidateFile(dataset, panel, method, "raw").write(rows)
        for method, rows in (("reference", deposited), ("random", random))
    )
    print(*written)


if __name__ == "__main__":
    main()
