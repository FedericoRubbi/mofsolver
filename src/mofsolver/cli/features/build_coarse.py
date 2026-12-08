# build_coarse.py
"""Coarse rows of a dataset (at most 256 atoms), sorted by the hash of their sample id, and the registry of its linker
types: <outdir>/<split>.npy (or shards), registry_<split>.json, <split>.audit.json.

    python -m mofsolver.cli.features.build_coarse --splits val,test,train --outdir <cache> --workers 8
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mofsolver.core.representation.coarse.audit import cache_audit
from mofsolver.core.representation.coarse.cache_builder import CacheBuilder
from mofsolver.core.representation.coarse.row import MAX_ATOMS, MODEL_BONDS


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=None, help="records directory (default: the dataset's)")
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--outdir", default="cache")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, help="a random subset of the records")
    parser.add_argument("--max-atoms", type=int, default=MAX_ATOMS)
    parser.add_argument("--tag", default=None, help="name of the output files and the sample ids (default: the split)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--geometry-limit", type=int, default=None, help="block geometries only for the first N records"
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse()
    out = Path(arguments.outdir)
    out.mkdir(parents=True, exist_ok=True)
    builder = CacheBuilder(
        arguments.root, arguments.limit, arguments.seed, arguments.geometry_limit, arguments.tag, arguments.max_atoms
    )
    for split in arguments.splits.split(","):

        def progress(done: int, total: int, rows: int, types: int, split: str = split) -> None:
            print(f"{split}: {done}/{total} chunks, {rows} rows, {types} types", flush=True)

        rows, excluded, registry = builder.build(split, arguments.workers, progress)
        name = arguments.tag or split
        if arguments.shards > 1:
            for shard, part in enumerate(np.array_split(np.arange(len(rows)), arguments.shards)):
                np.save(
                    out / f"{name}_{shard:02d}.npy",
                    np.asarray([rows[i] for i in part], dtype=object),
                    allow_pickle=True,
                )
        else:
            np.save(out / f"{name}.npy", np.asarray(rows, dtype=object), allow_pickle=True)
        registry.save(out / f"registry_{name}.json")
        audit = cache_audit(rows, excluded, split, arguments.max_atoms, MODEL_BONDS.version)
        types = registry.types.values()
        audit |= {
            "root": arguments.root,
            "types": len(registry.types),
            "types_with_smiles": sum(bool(t.get("smiles")) for t in types),
        }
        audit |= {"types_aut_approx": sum(bool(t.get("aut_approx")) for t in types), "shards": arguments.shards}
        (out / f"{name}.audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
