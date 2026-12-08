# unique.py
"""Uniqueness groups of every target.

python -m mofsolver.cli.evaluate.unique <dataset> test <method> <stage> [--workers 16]
-> results/scores/<dataset>_test/<method>__<stage>.unique.jsonl
"""

import argparse
import json
from collections import defaultdict
from multiprocessing import Pool

from mofsolver.evaluation.metrics.structure.uniqueness import UniquenessGroups
from mofsolver.utils.io.candidate_file import CandidateFile
from mofsolver.utils.io.result_files import ResultFiles


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "panel", "method", "stage"):
        parser.add_argument(name)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def groups(job: tuple[int, list[dict]]) -> dict:
    return UniquenessGroups.of_target(*job)


def main() -> None:
    args = arguments()
    by_target = defaultdict(list)
    for slot in CandidateFile(args.dataset, args.panel, args.method, args.stage).read():
        by_target[slot["target"]].append(slot)
    out = ResultFiles(args.dataset, args.panel, args.method, args.stage).path("unique")
    out.parent.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool, open(out, "w") as handle:
        for result in pool.imap_unordered(groups, sorted(by_target.items())):
            handle.write(json.dumps(result) + "\n")
    print("done", len(by_target), out)


if __name__ == "__main__":
    main()
