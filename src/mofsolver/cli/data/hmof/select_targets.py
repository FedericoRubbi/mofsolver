# select_targets.py
"""Selection of the 200 hMOF-100 test instances of the benchmark (panels/hmof_test.json).

The test split of the XtalNet release is visited in the order numpy.random.default_rng(0).permutation(9081). A structure
is kept when (1) the deposited structure is valid, (2) every organic linker is finite, and (3) every linker is a
chemically sensible molecule, i.e. its bond graph gives a sanitizable SMILES. The first 200 structures kept form the
panel. In panels/hmof_test.json, 'idx' lists them by their position in the XtalNet test split (the key of
records/test.lmdb), 'walked' is the number of structures visited, and 'excluded' counts the rejected structures by
reason.

    python -m mofsolver.cli.data.hmof.select_targets            prints whether the stored panel is reproduced

Needs the records (convert.py), the coarse rows (topology.build_coarse), and the conformers after linker.fix_smiles.
"""

import collections
import json
from multiprocessing import Pool

import numpy as np

from mofsolver import paths
from mofsolver.evaluation.metrics.structure.target_selection import deposited_is_valid, rejection

TEST_RECORDS, VISITED, TARGETS = 9081, 600, 200


def main() -> None:
    cache = paths.cache("hmof")
    rows = {int(r["sample_id"].split(":")[1]): r for r in np.load(cache / "test.npy", allow_pickle=True).tolist()}
    conformers = np.load(cache / "conformers.npz", allow_pickle=True)
    status = {str(i): str(s) for i, s in zip(conformers["ids"], conformers["status"], strict=True)}
    walk = np.random.default_rng(0).permutation(TEST_RECORDS)[:VISITED].tolist()
    keep, why = [], {}
    with Pool() as pool:
        for target, valid in pool.imap(deposited_is_valid, walk, chunksize=4):
            reason = rejection(target, rows, status) if valid else "reference_invalid"
            if reason:
                why[target] = reason
                continue
            keep.append(target)
            if len(keep) == TARGETS:
                break
        pool.terminate()
    walked = walk.index(keep[-1]) + 1
    stored = json.loads((paths.PANELS / "hmof_test.json").read_text())
    excluded = dict(collections.Counter(why[t] for t in walk[:walked] if t in why))
    reproduced = keep == stored["idx"] and excluded == stored["excluded"]
    print("walked", walked, "excluded", excluded, "| stored panel reproduced:", reproduced)


if __name__ == "__main__":
    main()
