# worker_pool.py
"""Spawned worker processes whose results arrive within a time limit, so that a terminated or deadlocked worker raises
an error instead of stalling the program."""

import multiprocessing
import os
from collections.abc import Callable, Iterable
from types import TracebackType

TIMEOUT = int(os.environ.get("POOL_TIMEOUT", 3 * 3600))  # s, for one map


class WorkerPool:
    """with WorkerPool(16, TruthTable.activate, ("val",)) as pool: rows = pool.map(score, jobs, chunksize=4). Spawned,
    not forked, so that it may be created before or after CUDA is initialised."""

    def __init__(self, workers: int, initializer: Callable | None = None, initargs: tuple = ()) -> None:
        self.pool = multiprocessing.get_context("spawn").Pool(workers, initializer, initargs)

    def map(self, function: Callable, jobs: Iterable, chunksize: int = 1) -> list:
        return self.pool.map_async(function, jobs, chunksize=chunksize).get(TIMEOUT)

    def close(self) -> None:
        self.pool.close()

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, kind: type | None, value: BaseException | None, traceback: TracebackType | None) -> None:
        self.close()
