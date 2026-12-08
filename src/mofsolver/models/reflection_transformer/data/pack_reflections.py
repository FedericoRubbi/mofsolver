# pack_reflections.py
"""Sticks of a large set packed without padding: the live sticks of all structures concatenated, with the offset of
every structure."""

from collections.abc import Iterable

import numpy as np


def pack(parts: Iterable[dict]) -> dict:
    """Padded parts (dicts of ids, st_p, st_v, st_h, st_n, lattice, n_atoms), packed one at a time, so that only one
    padded part is in memory."""
    columns = {key: [] for key in ("st_p", "st_v", "st_h", "st_n", "lattice", "n_atoms", "ids")}
    width = None
    for part in parts:
        counts = np.asarray(part["st_n"]).astype(np.int64)
        assert width in (None, part["st_p"].shape[1])
        width = part["st_p"].shape[1]
        live = np.arange(width)[None, :] < counts[:, None]  # [N, K]
        for key in ("st_p", "st_v", "st_h"):
            columns[key].append(part[key][live])
        for key in ("lattice", "n_atoms", "ids"):
            columns[key].append(part[key])
        columns["st_n"].append(counts)
    counts = np.concatenate(columns["st_n"])
    packed = {key: np.concatenate(columns[key]) for key in ("st_p", "st_v", "st_h")}
    packed["st_n"] = counts.astype(np.int32)
    packed["off"] = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)  # start of every structure
    packed |= {key: np.concatenate(columns[key]) for key in ("lattice", "n_atoms", "ids")}
    packed["width"] = np.int64(width)
    return packed
