# hmof_release.py
"""hMOF-100 as released with XtalNet -> the record format of this package: 4-byte contiguous keys in the order of the
release, patterns as float64, the release key and position kept."""

import collections
from pathlib import Path

import numpy as np

from mofsolver.utils.io.record_store import RecordStore
from mofsolver.utils.io.record_writer import RecordWriter


def convert_split(source: Path, target: Path, split: str) -> dict:
    """Converts one split; -> its summary (count, atom counts, elements)."""
    elements, sizes = collections.Counter(), []
    with RecordWriter(target / f"{split}.lmdb", map_size=8 << 30) as writer:
        for position, (key, record) in enumerate(RecordStore(split, source).iterate()):
            record.pop("structure", None)
            record["x"], record["y"] = np.asarray(record["x"], np.float64), np.asarray(record["y"], np.float64)
            record |= {"src_key": key, "src_pos": position, "split": split}
            elements.update({int(z) for z in record["atom_type"]})
            sizes.append(len(record["atom_type"]))
            writer.put(position, record)
    return {
        "n": len(sizes),
        "natoms_max": int(max(sizes)),
        "natoms_median": float(np.median(sizes)),
        "elements": {int(z): count for z, count in sorted(elements.items())},
    }
