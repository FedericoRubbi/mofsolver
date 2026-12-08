# panels.py
"""Test panels of XRDSol in two versions: in the cell selected by the lattice stage of MOFSolver (main row; Fair-MOF:
its conventional expansion, hMOF: the indexed primitive cell, the storage setting of hMOF) and in the deposited cell
(upper bound).

    python -m mofsolver.cli.baselines.xrdsol.panels <dataset> <panel>
"""

import json
import sys

from mofsolver import paths
from mofsolver.baselines.xrdsol.panel_entries import in_selected_cells, panel_entries
from mofsolver.baselines.xrdsol.released import write_split
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset

CELLS = {
    ("fairmof", "test"): paths.DATA / "fairmof/panels/cells_test.json",
    ("hmof", "test"): paths.PANELS / "hmof_test_cells.json",
}
MAP_SIZE = 4 << 30


def write_panel(entries: list[dict], name: str) -> None:
    directory = paths.DATA / f"baselines/xrdsol/panels/{name}"
    directory.mkdir(parents=True, exist_ok=True)
    write_split(entries, str(directory / "test.lmdb"), map_size=MAP_SIZE)


def main() -> None:
    dataset, panel = sys.argv[1], sys.argv[2]
    entries = panel_entries(dataset, panel)
    print(dataset, panel, "records", len(entries), "of", len(set(BenchmarkDataset(dataset).panel(panel))))
    write_panel(entries, f"{dataset}_{panel}_truecell")
    cells_path = CELLS[(dataset, panel)]
    if not cells_path.exists():
        print("no MOFSolver cells yet:", cells_path)
        return
    with open(cells_path) as handle:
        selected = in_selected_cells(entries, json.load(handle)["targets"], dataset)
    write_panel(selected, f"{dataset}_{panel}_mofcell")
    print("mofcell records", len(selected))


if __name__ == "__main__":
    main()
