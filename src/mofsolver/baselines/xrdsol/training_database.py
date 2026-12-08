# training_database.py
"""XRDSol's training database of a split: every record of the record format converted to an entry (record_entry),
with the counts of the dropped records by reason."""

import multiprocessing as mp
from collections import Counter
from collections.abc import Callable

import lmdb

from .record_entry import convert
from .released import write_split

MAP_SIZE = 64 << 30
PROGRESS_EVERY = 5000


def stored_records(path: str) -> list[tuple[bytes, int]]:
    """(stored value, position) of every record of an LMDB of the record format."""
    environment = lmdb.open(path, subdir=False, readonly=True, lock=False, readahead=False)
    with environment.begin() as transaction:
        items = [(value, int.from_bytes(key, "big")) for key, value in transaction.cursor() if len(key) == 4]
    environment.close()
    return items


def prepare_split(
    source: str, destination: str, max_atoms: int, workers: int, progress: Callable[[int, int, int], None] | None = None
) -> dict:
    """Writes the converted records of a split; `progress(done, records, kept)` every PROGRESS_EVERY records."""
    items = stored_records(source)
    entries, dropped = [], Counter()
    with mp.get_context("fork").Pool(workers, maxtasksperchild=200) as pool:
        jobs = ((value, position, max_atoms) for value, position in items)
        for i, (entry, reason) in enumerate(pool.imap(convert, jobs, chunksize=8)):
            if entry is None:
                dropped[reason] += 1
            else:
                entries.append(entry)
            if progress and (i + 1) % PROGRESS_EVERY == 0:
                progress(i + 1, len(items), len(entries))
    write_split(entries, destination, map_size=MAP_SIZE)
    return {"source": len(items), "kept": len(entries), "dropped": dict(dropped)}
