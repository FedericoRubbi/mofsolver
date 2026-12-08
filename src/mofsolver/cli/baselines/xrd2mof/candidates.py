# candidates.py
"""CIFs assembled by Xrd2MOF -> candidate file: three draws times four site counts, the first ten kept, draw by draw;
unsupported targets leave their slots empty.

    python -m mofsolver.cli.baselines.xrd2mof.candidates hmof|fairmof
"""

import sys
from pathlib import Path

from mofsolver import paths
from mofsolver.baselines.xrd2mof.generated_draws import SLOTS, target_draws
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.evaluation.benchmark.candidate_slots import filled_slots
from mofsolver.utils.io.candidate_file import CandidateFile


def main() -> None:
    dataset = sys.argv[1]
    generation = Path(f"{paths.HOME}/third_party/xrd2mof/src/data/generation_data_bench_{dataset}_test")
    panel = BenchmarkDataset(dataset).panel("test")
    drawn = {target: target_draws(f"{dataset}-{target}", generation) for target in panel}
    written = CandidateFile(dataset, "test", "xrd2mof", "raw").write(filled_slots(panel, drawn, SLOTS))
    print(
        dataset,
        "targets with candidates",
        sum(bool(d) for d in drawn.values()),
        "candidates",
        sum(len(d) for d in drawn.values()),
        written,
    )


if __name__ == "__main__":
    main()
