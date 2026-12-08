# candidates.py
"""PXRDGen samples (evaluate_flow.py) -> candidate file.

python -m mofsolver.cli.baselines.pxrdgen.candidates <dataset> <samples.pt> [--row pxrdgen]
"""

import argparse
import json

import numpy as np
import torch

from mofsolver import paths
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.evaluation.benchmark.candidate_slots import filled_slots
from mofsolver.utils.io.candidate_file import CandidateFile

SLOTS = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("pt")
    parser.add_argument("--row", default="pxrdgen")
    arguments = parser.parse_args()
    with open(f"{paths.DATA}/baselines/pxrdgen/{arguments.dataset}/test_ids.json") as handle:
        ids = json.load(handle)["test_ids"]
    samples = torch.load(arguments.pt, map_location="cpu", weights_only=False)
    fractional, z = samples["frac_coords"].numpy(), samples["atom_types"].numpy()  # [K, N, 3], [K, N]
    lattices, atoms = samples["lattices"].numpy(), samples["num_atoms"].numpy()  # [K, G, 3, 3], [K, G]
    draws = fractional.shape[0]
    offsets = np.concatenate([[0], np.cumsum(atoms[0])])  # [G + 1]
    drawn = {}
    for graph, record in enumerate(samples["input_data_batch"].to_data_list()):
        first, last = offsets[graph], offsets[graph + 1]
        assert last - first == int(record.num_atoms), "atom count mismatch"
        drawn[ids[int(record.id)]] = [
            {"z": z[k, first:last].astype(np.int64), "lat": lattices[k, graph].astype(float)}
            | {"frac": fractional[k, first:last].astype(float) % 1.0, "meta": {"sample": k}}
            for k in range(draws)
        ]
    panel = BenchmarkDataset(arguments.dataset).panel("test")
    written = CandidateFile(arguments.dataset, "test", arguments.row, "raw").write(filled_slots(panel, drawn, SLOTS))
    print(arguments.dataset, arguments.row, "targets", len(drawn), "K", draws, written)


if __name__ == "__main__":
    main()
