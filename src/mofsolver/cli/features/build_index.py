# build_index.py
"""Canonical labels of the observable reflections of one split, the training targets of the diffusion models
(idx/<dataset>_<split>.npz; failures in idx/<dataset>_<split>__errors.json).

    python -m mofsolver.cli.features.build_index --split train|val|test
"""

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from mofsolver import paths
from mofsolver.core.representation.reflections.canonical_index import CanonicalIndex
from mofsolver.core.representation.reflections.index_table import IndexTable
from mofsolver.core.representation.reflections.label_classes import MAX_INDEX

STICK_KEYS = ("ids", "st_p", "st_v", "st_h", "st_n", "lattice")
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default=paths.DATASET)
    parser.add_argument("--split", required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--n", type=int, default=0, help="first n structures (0: all)")
    arguments = parser.parse_args()
    started = time.time()
    packed = paths.lattice() / "stick" / f"{arguments.set}_{arguments.split}.ragged.npz"
    plain = paths.lattice() / "stick" / f"{arguments.set}_{arguments.split}.npz"
    sticks = np.load(packed if packed.exists() else plain)
    CanonicalIndex.sticks = {key: sticks[key] for key in STICK_KEYS + (("off",) if "off" in sticks.files else ())}
    count = arguments.n or len(CanonicalIndex.sticks["ids"])
    print(f"loaded {count} in {time.time() - started:.0f}s", flush=True)
    table = IndexTable(CanonicalIndex.sticks["ids"][:count])
    with Pool(arguments.workers) as pool:  # forked: the workers share the sticks copy-on-write
        for done, (i, entry, error) in enumerate(pool.imap_unordered(CanonicalIndex.entry, range(count), chunksize=64)):
            table.add(i, entry, error)
            if entry is not None and done % 20000 == 0:
                print(f"{done}/{count} {time.time() - started:.0f}s", flush=True)
    out, errors, large = table.arrays, table.errors, table.large
    target = paths.lattice() / "idx" / f"{arguments.set}_{arguments.split}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **out)
    total = int(out["n"].sum())
    print(
        f"wrote {target}: ok {out['ok'].sum()}/{count}, failures {len(errors)}, reflections {total}, "
        f"|h|>{MAX_INDEX}: {large} ({100 * large / max(total, 1):.3f} %), {time.time() - started:.0f}s"
    )
    for key in ("n_c", "n_ops"):
        print(key, dict(zip(*np.unique(out[key][out["ok"]], return_counts=True), strict=True)))
    if errors:
        target.with_name(f"{target.stem}__errors.json").write_text(json.dumps(errors, indent=1))
        print("first errors", list(errors.items())[:5])


if __name__ == "__main__":
    main()
