# refine_against_pattern.py
"""Refinement of relaxed candidates against the pattern (thesis, Section 'Refinement against the Pattern'): at most 100
FIRE steps on the uMOF-MH energy plus weight * N * Rwp^2 in the fixed cell; MOFSolver keeps its restraint.

    python -m mofsolver.cli.predict.structure.refine_against_pattern prep|run|merge <dataset> test <method> --lam 1 \\
        --tag refined_strong

prep writes the items, run relaxes them in `--shards` processes of the MACE environment (then the failed ones in one
process), merge writes the candidates of stage <tag>.
"""

import argparse

from mofsolver.assembly.relaxation.pattern_refinement_items import prepare
from mofsolver.assembly.relaxation.pattern_refinement_runs import PatternRefinementRuns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prep", "run", "merge"])
    parser.add_argument("dataset")
    parser.add_argument("panel")
    parser.add_argument("row")
    parser.add_argument("--from", default="relaxed")
    parser.add_argument("--tag", default="refined")
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--shards", type=int, default=4)
    arguments = parser.parse_args()
    source = getattr(arguments, "from")
    runs = PatternRefinementRuns(arguments.dataset, arguments.panel, arguments.row, arguments.tag)
    if arguments.mode == "prep":
        target = prepare(arguments.dataset, arguments.panel, arguments.row, source, arguments.tag)
        print("prepared", len(target.read_text().splitlines()))
    elif arguments.mode == "run":
        codes, failed, retry = runs.run(arguments.shards, arguments.lam, arguments.steps)
        print("shards exit", codes)
        if failed:
            print("retried", failed, "exit", retry)
    else:
        print(*runs.merge(source))


if __name__ == "__main__":
    main()
