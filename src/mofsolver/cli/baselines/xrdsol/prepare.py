# prepare.py
"""Records -> XRDSol's training database (record_entry), with the counts of every dropped record in PREPARE.json.

python -m mofsolver.cli.baselines.xrdsol.prepare --src <records> \\
    --out <folder> [--max-atoms 400] [--splits train,val,test]
"""

import argparse
import json
import os

from mofsolver.baselines.xrdsol.training_database import prepare_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-atoms", type=int, default=400)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--splits", default="train,val,test")
    arguments = parser.parse_args()
    os.makedirs(arguments.out, exist_ok=True)
    report = {}
    for split in arguments.splits.split(","):
        source, destination = os.path.join(arguments.src, f"{split}.lmdb"), os.path.join(arguments.out, f"{split}.lmdb")

        def progress(done: int, records: int, kept: int, split: str = split) -> None:
            print(f"{split} {done}/{records} kept {kept}", flush=True)

        report[split] = prepare_split(source, destination, arguments.max_atoms, arguments.workers, progress)
        print(split, json.dumps(report[split]), flush=True)
    with open(os.path.join(arguments.out, "PREPARE.json"), "w") as handle:
        summary = {"src": os.path.abspath(arguments.src), "max_atoms": arguments.max_atoms, "splits": report}
        json.dump(summary, handle, indent=1)


if __name__ == "__main__":
    main()
