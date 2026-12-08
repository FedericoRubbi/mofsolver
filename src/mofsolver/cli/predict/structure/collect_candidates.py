# collect_candidates.py
"""Candidates of MOFSolver: slot k = TOP * draw + rank, rank in the order of the refinement objective; raw = the refined
placement, relaxed = the end of its restrained relaxation.

    python -m mofsolver.cli.predict.structure.collect_candidates hmof test bench_hmof_test pred --draws 5 --top 2
"""

import argparse
from pathlib import Path

from mofsolver import paths
from mofsolver.assembly.placement.runs.panel_instance import read_panel
from mofsolver.assembly.placement.runs.run_candidates import RunCandidates
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.utils.io.candidate_file import CandidateFile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("panel")
    parser.add_argument("jpanel")
    parser.add_argument("cell")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--top", type=int, default=2)
    parser.add_argument("--row", default=None)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--runs", default=None, help="folder of the runs (default: runs/bench of the dataset)")
    arguments = parser.parse_args()
    runs = Path(arguments.runs) if arguments.runs else paths.runs(arguments.dataset) / "bench"
    method = arguments.row or ("mofsolver" if arguments.cell == "pred" else "mofsolver_true")
    panel = read_panel(paths.cache(arguments.dataset) / f"panel_{arguments.jpanel}.json")
    targets = {entry["sample_id"]: int(entry["bench_idx"]) for entry in panel}
    candidates = RunCandidates(arguments.top, targets)
    for draw in range(arguments.draws):
        directory = runs / f"{arguments.jpanel}_{arguments.cell}_d{draw}{arguments.suffix}"
        if not (directory / "summary.json").exists():
            print("missing draw", directory)
            continue
        candidates.add_draw(directory, draw)
    slots, benchmark = arguments.draws * arguments.top, BenchmarkDataset(arguments.dataset).panel(arguments.panel)
    for stage, found in (("raw", candidates.raw), ("relaxed", candidates.relaxed)):
        items = [
            dict(target=t, k=k, **found[(t, k)]) if (t, k) in found else {"target": t, "k": k}
            for t in benchmark
            for k in range(slots)
        ]
        present = sum((t, k) in found for t in benchmark for k in range(slots))
        print(
            stage,
            present,
            "/",
            len(benchmark) * slots,
            CandidateFile(arguments.dataset, arguments.panel, method, stage).write(items),
        )


if __name__ == "__main__":
    main()
