# inputs.py
"""Inputs of Xrd2MOF for the test targets: its own pattern recipe (their_pattern), the metal with its oxidation state,
and the linkers with their counts. Xrd2MOF supports one metal and one or two linker types; other targets are counted
as unsupported. On hMOF-100 the linkers are those of the inventory MOFSolver receives, with the oxidation states Zn 2,
Cu 2, V 4.

    python -m mofsolver.cli.baselines.xrd2mof.inputs hmof|fairmof
"""

import collections
import csv
import json
import sys
from pathlib import Path

import torch
from pymatgen.core import Lattice, Structure

from mofsolver import paths
from mofsolver.baselines.xrd2mof.hmof_linkers import HmofLinkers
from mofsolver.baselines.xrd2mof.test_cases import HEADER, TestCases
from mofsolver.baselines.xrd2mof.their_pattern import their_pattern
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset


def main() -> None:
    dataset = sys.argv[1]
    out = Path(f"{paths.HOME}/third_party/xrd2mof/src/data/bench_{dataset}_test")
    (out / "xrd").mkdir(parents=True, exist_ok=True)
    benchmark, hmof = BenchmarkDataset(dataset), HmofLinkers() if dataset == "hmof" else None
    single, dual, skipped = [], [], {}
    for target in benchmark.panel("test"):
        record, name = benchmark.record("test", target), f"{dataset}-{target}"
        metals, linkers, state = TestCases.composition(dataset, record, target, hmof)
        if reason := TestCases.unsupported(metals, linkers):
            skipped[name] = reason
            continue
        structure = Structure(Lattice(record["lattice_matrix"]), list(record["atom_type"]), record["atom_frac_pos"])
        torch.save(torch.tensor(their_pattern(structure, target), dtype=torch.float32), out / "xrd" / f"{name}.pt")
        (single if len(linkers) == 1 else dual).append(TestCases.case_row(name, metals[0], linkers, state))
    for file_name, rows in (
        ("test_cases.csv", single),
        ("test_cases_dual.csv", dual),
        ("test_cases_all.csv", single + dual),
    ):
        with open(out / file_name, "w", newline="") as handle:
            writer = csv.writer(handle, quoting=csv.QUOTE_MINIMAL)
            writer.writerow(HEADER)
            writer.writerows(rows)
    with open(out / "panel_coverage.json", "w") as handle:
        json.dump({"single": len(single), "dual": len(dual), "unsupported": skipped}, handle, indent=1)
    print(
        dataset,
        "single",
        len(single),
        "dual",
        len(dual),
        "unsupported",
        len(skipped),
        collections.Counter(skipped.values()),
    )


if __name__ == "__main__":
    main()
