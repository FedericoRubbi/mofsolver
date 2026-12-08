# cache.py
"""Coarse rows of chunks of records (a worker task of build_coarse), with the linker types they meet."""

import collections
import gzip
import pickle
from typing import ClassVar

import numpy as np

from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.utils.io.record_store import RecordStore

from .row import CoarseRow


class CoarseCache:
    """One record environment per worker process, opened on its first task."""

    environments: ClassVar[dict] = {}

    @classmethod
    def record(cls, split: str, root: str | None, index: int) -> dict | None:
        """Records are keyed by 4-byte (or, in older stores, 8-byte) big-endian indices."""
        if split not in cls.environments:
            cls.environments[split] = RecordStore(split, root).environment
        with cls.environments[split].begin() as transaction:
            value = transaction.get(int(index).to_bytes(4, "big")) or transaction.get(int(index).to_bytes(8, "big"))
        return None if value is None else pickle.loads(gzip.decompress(value))

    @classmethod
    def rows(cls, job: tuple) -> tuple[list[dict], collections.Counter, LinkerRegistry]:
        """job (split, indices, keep geometry, tag, root, max atoms) -> (rows, exclusion reasons, registry)."""
        split, indices, keep_geometry, tag, root, max_atoms = job
        registry, rows, excluded = LinkerRegistry(), [], collections.Counter()
        for index in indices:
            record = cls.record(split, root, index)
            if record is None:
                excluded["missing"] += 1
                continue
            try:
                rows.append(
                    CoarseRow.build(record, tag or split, int(index), max_atoms, registry, keep_geometry=keep_geometry)
                )
            except Exception as error:  # noqa: BLE001  (every failure excludes the structure and is counted by reason)
                excluded[str(error)[:60]] += 1
        return rows, excluded, registry


def chunks(count: int, limit: int | None, seed: int) -> list[np.ndarray]:
    """Record indices in chunks of about 500; with limit, a random subset."""
    indices = np.arange(count)
    if limit:
        indices = np.sort(np.random.default_rng(seed).choice(count, limit, replace=False))
    return [c for c in np.array_split(indices, max(1, len(indices) // 500)) if len(c)]
