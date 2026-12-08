# build_conformers.py
"""Conformers of every linker type of the registries (up to eight per type); types already in the output are kept.

python -m mofsolver.cli.features.build_conformers --registries a.json,b.json --out conformers.npz
"""

import argparse
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mofsolver.core.chemistry.conformers.conformer_generator import ConformerGenerator
from mofsolver.core.chemistry.conformers.conformer_table import ConformerTable
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry

SAVE_EVERY = 500


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registries", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    registry = LinkerRegistry.load_merged(args.registries.split(","))
    table = ConformerTable.load([args.out])
    todo = [(identity, t) for identity, t in registry.types.items() if identity not in table.entries][: args.limit]
    print(f"types {len(registry.types)}, existing {len(table.entries)}, to do {len(todo)}", flush=True)
    started, outcomes = time.time(), Counter()
    with Pool(args.workers) as pool:
        for k, (identity, conformers) in enumerate(pool.imap_unordered(ConformerGenerator.of_type, todo, chunksize=4)):
            table.entries[identity] = conformers
            outcomes[(conformers.status, conformers.force_field)] += 1
            if k % SAVE_EVERY == 0:
                print(f"{k}/{len(todo)} {time.time() - started:.0f}s {dict(outcomes)}", flush=True)
                table.save(args.out)
    table.save(args.out)
    entries = table.entries.values()
    summary = dict(
        types=len(table.entries),
        status=Counter(e.status for e in entries),
        ff=Counter(e.force_field for e in entries),
        n_conf_mean=float(np.mean([e.n_conformers for e in entries])),
        seconds=time.time() - started,
    )
    Path(args.out + ".audit.json").write_text(json.dumps(summary, indent=2, default=dict) + "\n")
    print(json.dumps(summary, default=dict))


if __name__ == "__main__":
    main()
