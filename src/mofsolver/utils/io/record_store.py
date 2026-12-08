# record_store.py
"""Records of one dataset split: an LMDB with key 4-byte big-endian index and value gzip(pickle(dict))."""

import gzip
import os
import pickle
from collections.abc import Iterator
from pathlib import Path

import lmdb

from mofsolver import paths


class RecordStore:
    """Read-only access to `{root}/{split}.lmdb`; no record is filtered. The environment is opened once per process, so
    that a store created before a fork is still valid in the workers."""

    def __init__(self, split: str, root: str | Path | None = None) -> None:
        self.path = f"{root or paths.model_records()}/{split}.lmdb"
        self._environment: lmdb.Environment | None = None
        self._process: int | None = None

    @property
    def environment(self) -> lmdb.Environment:
        if self._process != os.getpid():
            self._environment = lmdb.open(
                self.path, readonly=True, lock=False, subdir=False, readahead=False, meminit=False
            )
            self._process = os.getpid()
        return self._environment

    def __len__(self) -> int:
        with self.environment.begin() as transaction:
            return transaction.stat()["entries"]

    def read(self, index: int) -> dict | None:
        with self.environment.begin() as transaction:
            value = transaction.get(int(index).to_bytes(4, "big"))
        return None if value is None else pickle.loads(gzip.decompress(value))

    def iterate(self, limit: int | None = None, stride: int = 1) -> Iterator[tuple[int, dict]]:
        """(index, record) of every `stride`-th record in key order, at most `limit` of them."""
        with self.environment.begin() as transaction:
            for position, (key, value) in enumerate(transaction.cursor()):
                if position % stride:
                    continue
                if limit is not None and position // stride >= limit:
                    break
                yield int.from_bytes(key, "big"), pickle.loads(gzip.decompress(value))
