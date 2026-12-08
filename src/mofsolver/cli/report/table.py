# table.py
"""Rates of several methods and stages of one panel, as JSON and Markdown.

python -m mofsolver.cli.report.table <dataset> test --rows reference,mofsolver,... [--stages raw,relaxed] [--suffix _x]
-> results/tables/<dataset>_<panel><suffix>.{json,md}
"""

import argparse
import json

from mofsolver import paths
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.evaluation.metrics.rates.benchmark_rates import BenchmarkRates
from mofsolver.evaluation.metrics.rates.reference_values import ReferenceValues
from mofsolver.utils.io.result_files import ResultFiles

COLUMNS = {
    "a": [
        ("lat_ok_1", "lat_ok@1"),
        ("lat_ok_K", "lat_ok@K"),
        ("match5_1", "match_5@1"),
        ("match5_K", "match_5@K"),
        ("match10_1", "match_10@1"),
        ("match10_K", "match_10@K"),
    ],
    "b": [
        ("P", "P"),
        ("P_1", "P@1"),
        ("P_K", "P@K"),
        ("topo", "topo"),
        ("topo_1", "topo@1"),
        ("topo_K", "topo@K"),
        ("sm05_1", "SM@1"),
        ("sm05_K", "SM@K"),
    ],
    "c": [
        ("V", "V"),
        ("S", "S"),
        ("U", "U"),
        ("N", "N"),
        ("VSUN", "VSUN"),
        ("VSUNP", "VSUN+P"),
        ("any_VSNP", "any VSN+P"),
    ],
}
SINGLE_CANDIDATE_METHODS = ("reference", "random")


def markdown(rates: dict[str, dict]) -> str:
    lines = []
    for table, columns in COLUMNS.items():
        header = " | ".join(name for _, name in columns)
        lines.append(f"\n**({table})**\n\n| row | {header} |\n|---|" + "---:|" * len(columns))
        for row, values in rates.items():
            cells = " | ".join("-" if values.get(key) is None else f"{100 * values[key]:.1f}" for key, _ in columns)
            lines.append(f"| {row} | {cells} |")
    return "\n".join(lines) + "\n"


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
    energies = ReferenceValues(args.dataset, args.panel).energies()
    out = {}
    for method in args.rows.split(","):
        k = 1 if method in SINGLE_CANDIDATE_METHODS else args.k
        for stage in args.stages.split(","):
            files = ResultFiles(args.dataset, args.panel, method, stage)
            rates = BenchmarkRates(files, targets, k, energies, args.rwp, args.e_threshold).compute()
            if rates:
                out[f"{method}/{stage}"] = rates
    (paths.RESULTS / "tables").mkdir(exist_ok=True)
    stem = f"{args.dataset}_{args.panel}{args.suffix}"
    (paths.RESULTS / f"tables/{stem}.json").write_text(
        json.dumps(dict(rows=out, rwp=args.rwp, e_threshold=args.e_threshold), indent=1)
    )
    text = markdown(out)
    (paths.RESULTS / f"tables/{stem}.md").write_text(text)
    print(text.rstrip("\n"))


if __name__ == "__main__":
    main()
