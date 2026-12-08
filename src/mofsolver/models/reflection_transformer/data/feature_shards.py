# feature_shards.py
"""First stage of the featuriser: the sticks and the linker SMILES of the records of one split, in shards of raw/
<set>_<split>_<shard>.pkl (a completed shard is not computed again)."""

import gzip
import pickle
import time
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

import lmdb
import numpy as np

from mofsolver import paths
from mofsolver.core.diffraction.record_reflections import RecordReflections
from mofsolver.utils.parallel.time_limit import TimeLimit

from .record_linkers import record_linkers

SOURCES = {paths.DATASET: paths.records(), "hfairmof": paths.DATA / "hfairmof/records_round1"}
SOURCES["hfairmof31"] = paths.DATA / "hfairmof/records"
SHARD = 25000
LINKER_LIMIT = 120  # s per record
STICK_KEYS = ("st_p", "st_v", "st_h", "st_n", "lattice", "n_atoms")


def featurised(value: bytes) -> tuple[dict, list[str] | None]:
    """A stored record (gzipped pickle; hFair-MOF stores plain pickles) -> (its sticks or {"__error__"}, the SMILES of
    its linkers, or None when they could not be extracted)."""
    try:
        blob = gzip.compress(gzip.decompress(value), compresslevel=1)
    except OSError:
        blob = gzip.compress(value, compresslevel=1)
    sticks = RecordReflections.of(blob)
    if "__error__" in sticks:
        return sticks, None
    with TimeLimit(LINKER_LIMIT):
        name, linkers = record_linkers(blob)
    return sticks, [smiles for smiles, _, _ in linkers] if name and isinstance(linkers, list) else None


def stored_values(path: Path, start: int, stop: int) -> Iterator[bytes]:
    environment = lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False, meminit=False)
    with environment.begin() as transaction:
        for position, (_, value) in enumerate(transaction.cursor()):
            if position >= stop:
                break
            if position >= start:
                yield value


def stored_count(path: Path) -> int:
    with lmdb.open(str(path), subdir=False, readonly=True, lock=False).begin() as transaction:
        return transaction.stat()["entries"]


def write_shards(dataset: str, split: str, workers: int, max_shards: int | None = None, shard: int = SHARD) -> None:
    source = SOURCES[dataset] / f"{split}.lmdb"
    count = stored_count(source)
    raw = paths.lattice() / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for start in range(0, count if max_shards is None else min(count, max_shards * shard), shard):
        destination = raw / f"{dataset}_{split}_{start // shard:03d}.pkl"
        if destination.exists():
            continue
        started, records, smiles, errors, linker_failures = time.time(), [], [], 0, 0
        with Pool(workers, initializer=RecordReflections.start) as pool:
            for sticks, linkers in pool.imap(featurised, stored_values(source, start, start + shard), chunksize=8):
                if "__error__" in sticks:
                    errors += 1
                    continue
                records.append(sticks)
                smiles.append(linkers)
                linker_failures += linkers is None
        out = {"ids": np.array([r["rec_id"] for r in records])}
        out |= {key: np.stack([r[key] for r in records]) for key in STICK_KEYS[:3]}
        out["st_h"] = out["st_h"].astype(np.int16)
        out |= {
            "st_n": np.array([r["st_n"] for r in records], np.int32),
            "lattice": np.stack([r["lattice"] for r in records]),
        }
        out |= {"n_atoms": np.array([r["n_atoms"] for r in records], np.int32), "smiles": smiles}
        out["audit"] = {"read": min(shard, count - start), "stick_errors": errors, "linker_failures": linker_failures}
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(out, protocol=4))
        temporary.rename(destination)
        print(f"[{dataset}/{split}] shard {start // shard} {out['audit']} {time.time() - started:.0f}s", flush=True)
