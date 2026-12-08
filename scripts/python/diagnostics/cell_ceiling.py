# cell_ceiling.py
"""Diagnostic: the deposited atoms placed in the cell selected by the lattice stage reproduce the pattern wherever that
cell is correct (thesis, Section 'Main Results', last paragraph).

    python scripts/python/diagnostics/cell_ceiling.py hmof test   -> results/diag_cell_ceiling_hmof_test.json
"""

import json
import sys

import numpy as np
from pymatgen.core import Lattice

from mofsolver import paths
from mofsolver.core.crystal.cell_parameters import cell_parameters_from_metric
from mofsolver.core.lattice.setting_search import find_setting
from mofsolver.evaluation.benchmark.benchmark_dataset import SPLIT_OF, BenchmarkDataset
from mofsolver.evaluation.benchmark.reference_structure import ReferenceStructure
from mofsolver.evaluation.metrics.lattice.lattice_criteria import LatticeCriteria
from mofsolver.evaluation.metrics.structure.pattern_agreement import pattern_agreement

SETTING_TOLERANCE = 0.05
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
RWP_THRESHOLDS = (0.1, 0.2, 0.3, 0.36)


def in_selected_cell(reference: ReferenceStructure, conventional: list[float]) -> dict:
    """The reference expressed in the basis of the selected cell, with the selected cell parameters."""
    assert len(conventional) == 6
    selected = Lattice.from_parameters(*conventional).matrix  # [3, 3]
    setting, _ = find_setting(
        LatticeCriteria.reciprocal_metric(reference.lattice),
        LatticeCriteria.reciprocal_metric(selected),
        eps=SETTING_TOLERANCE,
        dets={1},
    )
    if setting is None:
        return dict(ok=False)
    # two conventions of the basis change are possible: keep the one that reproduces the selected metric
    best = None
    for change in (
        np.linalg.inv(setting.astype(float)),
        setting.T.astype(float),
        np.linalg.inv(setting.T.astype(float)),
        setting.astype(float),
    ):
        lattice = change @ reference.lattice  # [3, 3]
        error = np.abs(lattice @ lattice.T - selected @ selected.T).max() / np.abs(selected @ selected.T).max()
        if best is None or error < best[0]:
            best = (error, change, lattice)
    error, change, lattice = best
    fractional = (reference.fractional @ np.linalg.inv(change)) % 1.0  # the same Cartesian positions in the new basis
    predicted, true = (
        cell_parameters_from_metric(selected @ selected.T),
        cell_parameters_from_metric(lattice @ lattice.T),
    )
    _, rwp_reference = pattern_agreement(
        reference.atomic_numbers, reference.lattice, reference.fractional, reference.intensity
    )
    _, rwp_selected = pattern_agreement(
        reference.atomic_numbers, Lattice.from_parameters(*predicted).matrix, fractional, reference.intensity
    )
    return dict(
        ok=True,
        basis_err=float(error),
        edge=float(np.max(np.abs(predicted[:3] - true[:3]) / true[:3])),
        angle=float(np.max(np.abs(predicted[3:] - true[3:]))),
        rwp_ref=rwp_reference,
        rwp_in_pred_cell=rwp_selected,
    )


def main() -> None:
    dataset, panel = sys.argv[1], sys.argv[2]
    cells = json.loads((paths.PANELS / f"{dataset}_{panel}_cells.json").read_text())["targets"]
    data, split = BenchmarkDataset(dataset), SPLIT_OF[panel]
    out = []
    for t in data.panel(panel):
        selected = cells.get(str(t), {}).get("cells", [])
        if selected and selected[0]["lat_ok"]:
            out.append(dict(target=t, **in_selected_cell(data.reference(split, t), selected[0]["conv"])))
    found = [o for o in out if o["ok"]]
    rwp, edge = np.array([o["rwp_in_pred_cell"] for o in found]), np.array([o["edge"] for o in found])
    print(
        f"{dataset}/{panel}: lat_ok top cells {len(out)}, settings found {len(found)}, max basis err "
        f"{max(o['basis_err'] for o in found):.2e}"
    )
    print("cell edge error quantiles (rel):", np.quantile(edge, QUANTILES).round(4))
    print("Rwp of the reference in the predicted cell, quantiles:", np.quantile(rwp, QUANTILES).round(3))
    for threshold in RWP_THRESHOLDS:
        print(f"  Rwp <= {threshold}: {np.mean(rwp <= threshold):.2%}")
    with open(paths.RESULTS / f"diag_cell_ceiling_{dataset}_{panel}.json", "w") as handle:
        json.dump(out, handle, indent=0)


if __name__ == "__main__":
    main()
