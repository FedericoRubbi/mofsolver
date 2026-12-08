# lattice_subsets.py
"""Subsets of hMOF-100 used by the lattice stage: 2,000 validation patterns (seed 0) and the 200 benchmark targets;
training: all. The reflection and linker arrays written by featurise.assemble are cut in place (the full ones are kept
as <split>.full.npz).

    python -m mofsolver.cli.data.hmof.lattice_subsets
"""

import json

import numpy as np

from mofsolver import paths
from mofsolver.evaluation.benchmark.lattice_subsets import cut, filenames
from mofsolver.utils.io.record_store import RecordStore

VALIDATION_PATTERNS = 2000
KINDS = ("stick", "lig")


def main() -> None:
    lattice = paths.lattice("hmof")
    keep = {"test": filenames("test", json.loads((paths.PANELS / "hmof_test.json").read_text())["idx"])}
    validation = len(RecordStore("val", paths.records("hmof")))
    keep["val"] = filenames("val", np.random.default_rng(0).permutation(validation)[:VALIDATION_PATTERNS].tolist())
    for split in ("val", "test"):
        for kind in KINDS:
            kept, count = cut(lattice / f"{kind}/hmof_{split}.npz", keep[split])
            print(split, kind, kept, "of", count)
    exclusions = {"val": {"filenames": []}, "test": {"filenames": []}}
    (lattice / "exclusions.json").write_text(json.dumps(exclusions))


if __name__ == "__main__":
    main()
