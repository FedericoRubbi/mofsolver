# cache_builder.py
"""Coarse rows of one split (at most `max_atoms` atoms), sorted by the hash of their sample id, with the reasons of the
exclusions and the registry of the linker types they meet; the chunks of records run in worker processes."""

import collections
import hashlib
from collections.abc import Callable
from multiprocessing import Pool

from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.utils.io.record_store import RecordStore

from .cache import CoarseCache, chunks

Progress = Callable[[int, int, int, int], None]  # (chunks done, chunks, rows, linker types)
PROGRESS_EVERY = 50


class CacheBuilder:
    def __init__(
        self,
        root: str | None,
        limit: int | None,
        seed: int,
        geometry_limit: int | None,
        tag: str | None,
        max_atoms: int,
    ) -> None:
        self.root, self.limit, self.seed, self.geometry_limit = root, limit, seed, geometry_limit
        self.tag, self.max_atoms = tag, max_atoms

    def jobs(self, split: str) -> list[tuple]:
        return [
            (
                split,
                c,
                self.geometry_limit is None or int(c[0]) < self.geometry_limit,
                self.tag,
                self.root,
                self.max_atoms,
            )
            for c in chunks(len(RecordStore(split, self.root)), self.limit, self.seed)
        ]

    def build(
        self, split: str, workers: int, progress: Progress | None = None
    ) -> tuple[list[dict], collections.Counter, LinkerRegistry]:
        """(rows, excluded, registry); `progress` is called every PROGRESS_EVERY chunks."""
        jobs = self.jobs(split)
        rows, excluded, registry = [], collections.Counter(), LinkerRegistry()

        def collect(results: object) -> None:
            for k, (part, reasons, types) in enumerate(results):  # in job order, so that the registry is deterministic
                rows.extend(part)
                excluded.update(reasons)
                registry.merge(types)
                if progress and k % PROGRESS_EVERY == 0:
                    progress(k, len(jobs), len(rows), len(registry.types))

        if workers > 1:
            with Pool(workers) as pool:
                collect(pool.imap(CoarseCache.rows, jobs))
        else:
            collect(map(CoarseCache.rows, jobs))
        rows.sort(key=lambda r: hashlib.sha256(r["sample_id"].encode()).hexdigest())
        return rows, excluded, registry
