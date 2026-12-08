# ablation_table.py
"""Joint against sequential generation (thesis, Section 'Ablations'): one line per run of `cli.predict.structure.place`,
and the paired comparisons.

    python -m mofsolver.cli.report.ablation_table --panel dev \
        --rows S0=<run>,J0=<run>,S1=<run>,J1=<run>,R0=<run>,R1=<run> --out table.json

Rows: connectivity of the sequential model (S), of Topology MiDi (J) or deposited (R); starting placements random (0)
or by Topology MiDi (1). valid@8 = any of the eight relaxed placements of lowest refinement objective is valid; zero =
the best of the 64 starts realises the connectivity exactly (objective below 1e-6). Pairs are compared per instance
with the exact McNemar test.
"""

import argparse
import json
from pathlib import Path

from mofsolver import paths
from mofsolver.assembly.placement.runs.panel_instance import read_panel
from mofsolver.evaluation.metrics.rates.ablation_outcomes import comparison, counts, run_outcomes

PAIRS = [("J1", "S0"), ("J0", "S0"), ("J1", "J0"), ("R1", "R0"), ("S1", "S0"), ("J1", "S1"), ("J0", "R0"), ("J1", "R0")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--panel", default="dev")
    parser.add_argument("--k", type=int, default=8)
    arguments = parser.parse_args()
    panel = {entry["sample_id"]: entry for entry in read_panel(paths.cache() / f"panel_{arguments.panel}.json")}
    runs = dict(pair.split("=") for pair in arguments.rows.split(","))
    rows = {name: run_outcomes(run, arguments.k, panel) for name, run in runs.items()}
    table = {name: counts(outcomes) for name, outcomes in rows.items()}
    comparisons = {f"{x}_vs_{y}": comparison(rows[x], rows[y]) for x, y in PAIRS if x in rows and y in rows}
    out = Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"panel": arguments.panel, "k": arguments.k, "table": table, "comparisons": comparisons}
    out.write_text(json.dumps(result, indent=1) + "\n")
    for name, t in table.items():
        dims = " ".join(f"{d}-D {t['by_dim'][d]['valid']}/{t['by_dim'][d]['n']}" for d in (1, 2, 3))
        print(
            f"{name:4s} valid@{arguments.k} {t['valid']:3d}/{t['n']}  zero-loss {t['zero']:3d}  {dims}  {t['failures']}"
        )
    for key, c in comparisons.items():
        print(key, c["all"], "dim3", c["dim3"])


if __name__ == "__main__":
    main()
