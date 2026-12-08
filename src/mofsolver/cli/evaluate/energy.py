# energy.py
"""Stability runs of a method on the GPU (relaxation.energy_runs), and the relaxed candidates of the compared methods.

python -m mofsolver.cli.evaluate.energy prep|run|merge <dataset> test <method> <stage> [--shards 4] [--gpu 0]
python -m mofsolver.cli.evaluate.energy relaxed <dataset> test <method>
python -m mofsolver.cli.evaluate.energy refs <dataset> test
"""

import argparse

from mofsolver.assembly.relaxation.energy_runs import EnergyRuns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prep", "run", "merge", "relaxed", "refs"))
    parser.add_argument("dataset")
    parser.add_argument("panel")
    parser.add_argument("method", nargs="?")
    parser.add_argument("stage", nargs="?", default="raw")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    runs = EnergyRuns(args.dataset, args.panel, args.method, args.stage)
    if args.command == "prep":
        written, done = runs.prepare()
        print("prepared", written, "already done", done)
    elif args.command == "run":
        print("shards exit", runs.run(args.shards, args.gpu))
    elif args.command == "merge":
        print("merged", runs.merge())
    else:
        print(runs.write_relaxed() if args.command == "relaxed" else runs.write_references())


if __name__ == "__main__":
    main()
