# candidates.py
"""deCIFer generations -> candidate file: slot k of a target is its k-th generation; a target whose CIF exceeds the
context, or an unreadable CIF, leaves the slot empty.

    python -m mofsolver.cli.baselines.decifer.candidates <dataset> <eval dir> [--k 10] [--row decifer]
"""

import argparse
import warnings
from pathlib import Path

from mofsolver.baselines.decifer.generation_slots import slot
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.utils.io.candidate_file import CandidateFile


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--row", default="decifer")
    arguments = parser.parse_args()
    slots, counts = [], {"file": 0, "cif": 0, "parsed": 0}
    for target in BenchmarkDataset(arguments.dataset).panel("test"):
        for k in range(arguments.k):
            path = arguments.eval_dir / f"{arguments.dataset}-test-{target}_{k}.pkl.gz"
            slots.append({"target": target, "k": k} | slot(path, counts))
    written = CandidateFile(arguments.dataset, "test", arguments.row, "raw").write(slots)
    print(arguments.dataset, arguments.row, counts, written)


if __name__ == "__main__":
    main()
