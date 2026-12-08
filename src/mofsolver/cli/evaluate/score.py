# score.py
"""Scores of a candidate file (every criterion but stability and uniqueness).

    python -m mofsolver.cli.evaluate.score <dataset> test <method> <stage> [--workers 16]
    -> results/scores/<dataset>_test/<method>__<stage>.jsonl

Workers receive whole targets, and every candidate has 600 s (a hang on a degenerate cell must not stall the pool).
"""

import argparse
import json
import time
from multiprocessing import get_context

from mofsolver.evaluation.benchmark.benchmark_dataset import SPLIT_OF
from mofsolver.evaluation.metrics.candidate_score import CandidateScore
from mofsolver.evaluation.metrics.structure.novelty_index import NoveltyIndex
from mofsolver.utils.io.candidate_file import CandidateFile
from mofsolver.utils.io.result_files import ResultFiles

TASKS_PER_WORKER_IN_TARGETS = 50
PRINT_EVERY_TARGETS = 20


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "panel", "method", "stage"):
        parser.add_argument(name)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    split = SPLIT_OF[args.panel]
    slots = sorted(
        CandidateFile(args.dataset, args.panel, args.method, args.stage).read(), key=lambda c: (c["target"], c["k"])
    )
    per_target = max(1, len(slots) // max(1, len({c["target"] for c in slots})))
    NoveltyIndex.of(args.dataset)  # built or loaded before the fork
    out = ResultFiles(args.dataset, args.panel, args.method, args.stage).path("scores")
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    context = get_context("fork")
    with (
        context.Pool(args.workers, maxtasksperchild=TASKS_PER_WORKER_IN_TARGETS * per_target) as pool,
        open(out, "w") as handle,
    ):
        jobs = [(slot, split) for slot in slots]
        for i, result in enumerate(pool.imap(CandidateScore.within_limit, jobs, chunksize=per_target)):
            handle.write(json.dumps(result) + "\n")
            if (i + 1) % (PRINT_EVERY_TARGETS * per_target) == 0:
                print(f"{i + 1}/{len(slots)} {time.time() - started:.0f}s", flush=True)
    print(f"done {len(slots)} in {time.time() - started:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
