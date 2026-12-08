# convert.py
"""hMOF-100: the records released with XtalNet -> the record format of this package (4-byte contiguous keys in the order
of the release; `src_pos` is the index XtalNet uses).

    python -m mofsolver.cli.data.hmof.convert --src <release>/hmof_100 --out data/hmof/records
"""

import argparse
import json
from pathlib import Path

from mofsolver.evaluation.benchmark.hmof_release import convert_split
from mofsolver.paths import SPLITS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in SPLITS:
        summary[split] = convert_split(Path(arguments.src), out, split)
        print(split, json.dumps(summary[split]), flush=True)
    report = {"src": str(Path(arguments.src).resolve()), "splits": summary}
    (out / "CONVERT.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
