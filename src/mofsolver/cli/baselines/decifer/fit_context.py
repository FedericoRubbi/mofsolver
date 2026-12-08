# fit_context.py
"""The CIFs of the training and validation splits that fit the context of deCIFer (3,076 tokens): the serialized
datasets of its preparation without the longer ones, and the counts in dataset/FIT_CONTEXT.json.

    python -m mofsolver.cli.baselines.decifer.fit_context hmof|fairmof
"""

import json
import sys

from mofsolver import paths
from mofsolver.baselines.decifer.context_fit import MAX_TOKENS, fitting


def main() -> None:
    dataset = sys.argv[1]
    directory = f"{paths.DATA}/baselines/decifer/{dataset}"
    report = {}
    for split in ("train", "val"):
        report[split] = fitting(
            f"{directory}/{split}/prep/serialized/test.h5", f"{directory}/dataset/serialized/{split}.h5"
        )
        print(dataset, split, report[split], flush=True)
    with open(f"{directory}/dataset/FIT_CONTEXT.json", "w") as handle:
        json.dump({"max_tokens": MAX_TOKENS, "splits": report}, handle, indent=1)


if __name__ == "__main__":
    main()
