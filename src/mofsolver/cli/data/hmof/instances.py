# instances.py
"""The hMOF-100 benchmark instances in the cells selected by the lattice stage. hMOF-100 stores every structure in its
primitive cell, so the selected (primitive) cell is used as it is; Fair-MOF's is expanded to the conventional cell of its
own Bravais lattice.

    python -m mofsolver.cli.data.hmof.instances     -> cache/panel_bench_hmof_test.json
"""

import json

from mofsolver import paths
from mofsolver.evaluation.benchmark.panel_cells import benchmark_entry

DEFINITION = (
    "hMOF-100 benchmark panel, cell = FOM-top candidate of the retrained hMOF lattice pipeline, "
    "indexed (primitive) cell"
)


def main() -> None:
    panel = json.loads((paths.cache("hmof") / "panel_test.json").read_text())["panel"]
    cells = json.loads((paths.PANELS / "hmof_test_cells.json").read_text())["targets"]
    entries = [benchmark_entry(entry, cells) for entry in panel]
    out = {"name": "bench_hmof_test", "split": "test", "definition": DEFINITION, "panel": entries}
    (paths.cache("hmof") / "panel_bench_hmof_test.json").write_text(json.dumps(out, indent=0))
    with_cell, right = sum("cell_pred" in e for e in entries), sum(e.get("lattice") == "ok" for e in entries)
    print(len(entries), "entries,", with_cell, "with a cell,", right, "lat_ok")


if __name__ == "__main__":
    main()
