# candidates_released.py
"""XtalNet on hMOF-100 (checkpoints released by its authors): the first ten draws of every target of the panel.

    python -m mofsolver.cli.baselines.xtalnet.candidates_released <dump.pt> [<dump.pt> ...] [--extra <dump.pt> ...]

The dumps are written by `sample_released` (one per set of targets or seeds). A target takes its draws from the first
dump that holds it, then from the dumps named after `--extra`, in order. The benchmark used 15 samples of 42, 43 and 44
as sampling seeds: draws 0-7 of one dump, draws 8-9 of the same dump or of an extra one.
"""

import argparse
import json

import numpy as np
import torch

from mofsolver import paths
from mofsolver.evaluation.benchmark.candidate_slots import filled_slots
from mofsolver.utils.io.candidate_file import CandidateFile

SLOTS = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dumps", nargs="+")
    parser.add_argument("--extra", nargs="*", default=[])
    arguments = parser.parse_args()
    with open(paths.PANELS / "hmof_test.json") as handle:
        panel = [int(i) for i in json.load(handle)["idx"]]
    drawn = {target: [] for target in panel}
    for path in arguments.dumps + arguments.extra:  # the order fixes the order of the draws
        for record in torch.load(path, weights_only=False)["records"]:
            target = int(record["idx"])
            if target not in drawn or (path in arguments.dumps and drawn[target]):
                continue
            z = np.asarray(record["z"], np.int64)
            for fractional, lattice in record["cands"]:
                drawn[target].append(
                    {"z": z, "lat": np.asarray(lattice, float), "frac": np.asarray(fractional, float) % 1.0, "meta": {}}
                )
    short = sum(len(draws) < SLOTS for draws in drawn.values())
    written = CandidateFile("hmof", "test", "xtalnet", "raw").write(filled_slots(panel, drawn, SLOTS))
    print(written, "targets with < 10 draws:", short)


if __name__ == "__main__":
    main()
