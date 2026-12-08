# connectivity_table.py
"""Connectivity rates of several methods and stages of one panel.

python -m mofsolver.cli.report.connectivity_table <dataset> test --rows reference,mofsolver,... [--stages raw,relaxed]
-> results/tables/<dataset>_<panel>_topo<suffix>.json
"""

import argparse
import json

from mofsolver import paths
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.evaluation.metrics.rates.connectivity_rates import ConnectivityRates
from mofsolver.evaluation.metrics.rates.reference_values import ReferenceValues
from mofsolver.utils.io.result_files import ResultFiles

COLUMNS = [
    "has_graph",
    "topo",
    "topo_1",
    "topo_K",
    "U_topo",
    "N_topo",
    "VSUN_topo",
    "VSUNP_topo",
    "VSUN_topo_lig",
    "VSUN_lig",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("panel")
    parser.add_argument("--rows", required=True, help="methods, comma-separated")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rwp", type=float, default=0.2)
    parser.add_argument("--e-threshold", type=float, default=0.100)
    parser.add_argument("--stages", default="raw,relaxed")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    targets = BenchmarkDataset(args.dataset).panel(args.panel)
    energies, certificates = (
        ReferenceValues(args.dataset, args.panel).energies(),
        ReferenceValues(args.dataset, args.panel).certificates(),
    )
    out = {}
    for method in args.rows.split(","):
        k = 1 if method == "reference" else args.k
        for stage in ("raw",) if method == "reference" else args.stages.split(","):
            files = ResultFiles(args.dataset, args.panel, method, stage)
            rates = ConnectivityRates(files, targets, k, energies, certificates, args.rwp, args.e_threshold).compute()
            if rates:
                out[f"{method}/{stage}"] = rates
    destination = paths.RESULTS / f"tables/{args.dataset}_{args.panel}_topo{args.suffix}.json"
    destination.write_text(json.dumps(dict(rows=out, rwp=args.rwp, e_threshold=args.e_threshold), indent=1))
    print("| row | " + " | ".join(COLUMNS) + " | energies |")
    for name, rates in out.items():
        print(f"| {name} | " + " | ".join(f"{100 * rates[c]:.1f}" for c in COLUMNS) + f" | {rates['energy_done']} |")


if __name__ == "__main__":
    main()
