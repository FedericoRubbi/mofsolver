# candidates_panel.py
"""XtalNet samples of a retrained model (`sample_panel`) -> candidate file.

python -m mofsolver.cli.baselines.xtalnet.candidates_panel <dataset> <panel> <dump.pt> <row> [--k 10]
"""

import argparse

import numpy as np
import torch

from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.evaluation.benchmark.candidate_slots import filled_slots
from mofsolver.utils.io.candidate_file import CandidateFile


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "panel", "dump", "row"):
        parser.add_argument(name)
    parser.add_argument("--k", type=int, default=10)
    arguments = parser.parse_args()
    dump = torch.load(arguments.dump, weights_only=False)
    assert not dump.get("partial"), "dump is partial"
    panel = BenchmarkDataset(arguments.dataset).panel(arguments.panel)
    drawn = {}
    for record in dump["records"]:
        z, target = np.asarray(record["z"], np.int64), int(record["target"])
        drawn[target] = [
            {"z": z, "lat": np.asarray(lattice, float), "frac": np.asarray(fractional, float) % 1.0}
            | {"meta": {"draw": j, "cpcp": float(record["cpcp"][j])}}
            for j, (fractional, lattice) in enumerate(record["cands"][: arguments.k])
        ]
    found = sum(target in drawn for target in panel)
    written = CandidateFile(arguments.dataset, arguments.panel, arguments.row, "raw").write(
        filled_slots(panel, drawn, arguments.k)
    )
    print(arguments.dataset, arguments.panel, arguments.row, "targets in dump", found, "of", len(panel), written)


if __name__ == "__main__":
    main()
