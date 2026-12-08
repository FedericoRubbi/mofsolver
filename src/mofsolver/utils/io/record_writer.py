# record_writer.py
"""Writes records in the format of RecordStore: an LMDB with a big-endian integer key and value gzip(pickle(dict))."""

import gzip
import pickle
from pathlib import Path

import lmdb


class RecordWriter:
    """Records are committed every `commit_every` puts and on close; use as a context manager."""

    def __init__(
        self,
        path: str | Path,
        map_size: int = 1 << 40,
        key_bytes: int = 4,
        compresslevel: int = 9,
        commit_every: int = 5000,
    ) -> None:
        self.environment = lmdb.open(str(path), subdir=False, map_size=map_size, meminit=False, map_async=True)
        self.key_bytes, self.compresslevel, self.commit_every = key_bytes, compresslevel, commit_every
        self.transaction, self.pending = self.environment.begin(write=True), 0

    def put(self, index: int, record: dict) -> None:
        self.put_raw(
            int(index).to_bytes(self.key_bytes, "big"), gzip.compress(pickle.dumps(record), self.compresslevel)
        )

    def put_raw(self, key: bytes, value: bytes) -> None:
        self.transaction.put(key, value)
        self.pending += 1
        if self.pending % self.commit_every == 0:
            self.transaction.commit()
            self.transaction = self.environment.begin(write=True)

    def close(self) -> None:
        self.transaction.commit()
        self.environment.sync()
        self.environment.close()

    def __enter__(self) -> "RecordWriter":
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()
