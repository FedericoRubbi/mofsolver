# thesis_tables.py
"""Every table of Chapter 9 that is computed from the benchmark, from the per-candidate results in results/.

    python -m mofsolver.cli.report.thesis_tables [--dataset hmof|fairmof] [--aggregate] [--json out.json]

--aggregate prints the stored rates instead of recomputing them; --json writes all numbers, unrounded.

| thesis table                        | printed by   |
|-------------------------------------|--------------|
| lattice prediction                  | lattice      |
| pattern, connectivity and structure | match        |
| validity, stability, ..., VSUN      | vsun         |
| connectivity uniqueness and novelty | connectivity |
| refinement against the pattern      | refinement   |
| energies                            | energy       |
| scaling with the size of the cell   | scaling      |
"""

import argparse
import json

from mofsolver import paths
from mofsolver.evaluation.metrics.rates.thesis_rates import METHODS, SIZE_METHODS, ThesisRates

NAMES = dict(
    reference="Deposited structure",
    mofsolver="MOFSolver",
    xtalnet="XtalNet",
    xrdsol="XRDSol",
    xrd2mof="Xrd2MOF",
    decifer="deCIFer",
    pxrdgen="PXRDGen",
    xrdsol_true="XRDSol (deposited cell)",
)
WITH_REFERENCE = ["reference", *METHODS]


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}"


def print_rows(
    rates: dict,
    methods: list[str],
    columns: tuple[str, ...],
    stages: tuple[str, ...] = ("raw", "relaxed"),
    width: int = 6,
) -> None:
    for method in methods:
        for stage in ("raw",) if method == "reference" else stages:
            label = f"{NAMES[method]:26s}" + (f" {stage:8s}" if len(stages) > 1 else "")
            print(label, *(f"{percent(rates[f'{method}/{stage}'][c]):>{width}s}" for c in columns))


def print_tables(rates: dict, by_size: list[dict]) -> None:
    print("\nLattice prediction (raw candidates): match @1, match @10, 5 % @1, 10 % @1")
    print("  (Note: MOFSolver match @10 here scores the 10 structure candidates, which share the top-1 cell;")
    print("   the thesis table instead reports match @10 over the 10 distinct top-FoM cells of the lattice stage.)")
    print_rows(rates, METHODS, ("lat_ok_1", "lat_ok_K", "match5_1", "match10_1"), stages=("raw",))
    print("\nPattern (slot, @1, @10), connectivity (@1, @10), structure (@1, @10)")
    print_rows(rates, METHODS, ("P", "P_1", "P_K", "c_topo_1", "c_topo_K", "sm05_1", "sm05_K"))
    print("\nV, S, U, N, VSUN, VSUN+P, linkers intact, VSUN with intact linkers")
    print_rows(rates, WITH_REFERENCE, ("V", "S", "U", "N", "VSUN", "VSUNP", "ligands_intact", "c_VSUN_lig"))
    print("\nConnectivity: U, N, VSUN, VSUN with intact linkers")
    print_rows(rates, WITH_REFERENCE, ("c_U_topo", "c_N_topo", "c_VSUN_topo", "c_VSUN_topo_lig"))
    print("\nRefinement against the pattern, weight 1 (relaxed -> refined): pattern @10, V, VSUN, VSUN+P")
    for method in METHODS:
        relaxed, refined = rates[f"{method}/relaxed"], rates.get(f"{method}/refined_strong")
        if refined:
            print(
                f"{NAMES[method]:26s}",
                *(f"{percent(relaxed[c]):>5s} -> {percent(refined[c]):<5s}" for c in ("P_K", "V", "VSUN", "VSUNP")),
            )
    print("\nMedian energy above the relaxed deposited structure (meV/atom): raw, relaxed")
    for method in SIZE_METHODS:
        print(
            f"{NAMES[method]:26s}",
            *(f"{rates[f'{method}/{stage}']['dE_median_meV']:8.1f}" for stage in ("raw", "relaxed")),
        )
    print(
        "\nBy atoms in the cell (relaxed): n, then V and intact linkers of MOFSolver, XtalNet, XRDSol, deCIFer, PXRDGen"
    )
    for row in by_size:
        print(
            f"{row['atoms']:>8s} {row['n']:4d}",
            *(f"{percent(row[m]['V']):>6s} {percent(row[m]['lig']):>6s}" for m in SIZE_METHODS),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="hmof", choices=["hmof", "fairmof"])
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--json")
    args = parser.parse_args()
    if args.aggregate:
        stored = json.loads((paths.RESULTS / f"tables/{args.dataset}_test.json").read_text())
        rates, by_size = stored["rates"], stored["by_size"]
    else:
        thesis = ThesisRates(args.dataset)
        rates, by_size = thesis.rates(), thesis.by_size()
    print_tables(rates, by_size)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(dict(rates=rates, by_size=by_size), handle, indent=1)


if __name__ == "__main__":
    main()
