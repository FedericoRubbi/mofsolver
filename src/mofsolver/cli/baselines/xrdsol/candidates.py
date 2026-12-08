# candidates.py
"""XRDSol samples -> candidate file.

python -m mofsolver.cli.baselines.xrdsol.candidates <dataset> <panel> <solutions.pt> <row> [--k 10]
"""

import argparse

import numpy as np
import torch
from pymatgen.core import Lattice

from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.evaluation.benchmark.candidate_slots import filled_slots
from mofsolver.utils.io.candidate_file import CandidateFile


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "panel", "pt", "row"):
        parser.add_argument(name)
    parser.add_argument("--k", type=int, default=10)
    arguments = parser.parse_args()
    drawn = {}
    for solution in torch.load(arguments.pt, weights_only=False).values():
        lengths, angles = [float(x) for x in solution["lengths"]], [float(x) for x in solution["angles"]]
        lattice, z = Lattice.from_parameters(*lengths, *angles).matrix, np.asarray(solution["atom_types"], np.int64)
        fractional = solution["pred_frac_coords"][: arguments.k]
        drawn[int(solution["src_index"])] = [{"z": z, "lat": lattice, "frac": np.asarray(f, float)} for f in fractional]
    slots = filled_slots(BenchmarkDataset(arguments.dataset).panel(arguments.panel), drawn, arguments.k)
    written = CandidateFile(arguments.dataset, arguments.panel, arguments.row, "raw").write(slots)
    print(sum(slot.get("z") is not None for slot in slots), "/", len(slots), written)


if __name__ == "__main__":
    main()
