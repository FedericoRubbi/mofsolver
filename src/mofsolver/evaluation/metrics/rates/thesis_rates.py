# thesis_rates.py
"""Every rate of the benchmark tables of Chapter 9, from the per-candidate results in results/. The Fair-MOF results are
numbers only, with anonymous targets (results/README.md)."""

import csv

from mofsolver import paths
from mofsolver.utils.io.result_files import ResultFiles

from .benchmark_rates import BenchmarkRates
from .connectivity_rates import ConnectivityRates
from .reference_values import ReferenceValues

METHODS = ["mofsolver", "xtalnet", "xrdsol", "xrd2mof", "decifer", "pxrdgen", "xrdsol_true"]
SIZE_METHODS = ("mofsolver", "xtalnet", "xrdsol", "decifer", "pxrdgen")
STAGES = ("raw", "relaxed", "refined", "refined_strong")
SIZE_BINS = {"hmof": [(0, 40), (41, 60), (61, 80), (81, 100)], "fairmof": [(0, 60), (61, 100), (101, 160), (161, 256)]}
K, RWP, ENERGY_WINDOW = 10, 0.2, 0.100
PANEL = "test"


class ThesisRates:
    def __init__(self, dataset: str) -> None:
        self.dataset = dataset

    def targets(self) -> dict[int, int]:
        """{target: atoms in the cell} of the test panel."""
        with open(paths.PANELS / f"{self.dataset}_test_targets.csv") as handle:
            return {int(row["target"]): int(row["n_atoms"]) for row in csv.DictReader(handle)}

    def rates(self) -> dict[str, dict]:
        """{method/stage: every rate of the main tables}; the connectivity rates carry the prefix c_."""
        targets = list(self.targets())
        references = ReferenceValues(self.dataset, PANEL)
        energies, certificates = references.energies(), references.certificates()
        out = {}
        for method in ["reference", *METHODS]:
            k = 1 if method == "reference" else K
            for stage in ("raw",) if method == "reference" else STAGES:
                files = ResultFiles(self.dataset, PANEL, method, stage)
                rates = BenchmarkRates(files, targets, k, energies, RWP, ENERGY_WINDOW).compute()
                if rates is None:
                    continue
                connectivity = (
                    ConnectivityRates(files, targets, k, energies, certificates, RWP, ENERGY_WINDOW).compute() or {}
                )
                out[f"{method}/{stage}"] = {**rates, **{f"c_{key}": value for key, value in connectivity.items()}}
        return out

    def by_size(self) -> list[dict]:
        """Validity and intact linkers of the relaxed candidates by the number of atoms in the cell."""
        n_atoms, out = self.targets(), []
        for low, high in SIZE_BINS[self.dataset]:
            targets = {t for t, n in n_atoms.items() if low <= n <= high}
            row = dict(atoms=f"{low}-{high}", n=len(targets))
            for method in SIZE_METHODS:
                scores = [
                    r
                    for r in ResultFiles(self.dataset, PANEL, method, "relaxed").rows("scores")
                    if r["target"] in targets
                ]
                slots = K * len(targets)
                row[method] = dict(
                    V=sum(bool(r["valid"]) for r in scores) / slots,
                    lig=sum(bool(r["ligands_intact"]) for r in scores) / slots,
                )
            out.append(row)
        return out
