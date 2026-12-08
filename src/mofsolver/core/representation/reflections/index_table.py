# index_table.py
"""The canonical labels of one split as stored arrays (idx/<dataset>_<split>.npz): at most STORED_REFLECTIONS
reflections per structure, with the metric, projection, centring and symmetry of its entry."""

import numpy as np

from .canonical_index import STORED_REFLECTIONS
from .label_classes import MAX_INDEX

ENTRY_KEYS = ("G", "proj", "n_c", "n_ops", "T")


class IndexTable:
    def __init__(self, identities: np.ndarray) -> None:
        count = len(identities)
        self.arrays = {
            "ids": identities,
            "n": np.zeros(count, np.int16),
            "hkl": np.zeros((count, STORED_REFLECTIONS, 3), np.int8),
            "tt": np.zeros((count, STORED_REFLECTIONS), np.float32),
            "I": np.zeros((count, STORED_REFLECTIONS), np.float32),
            "G": np.zeros((count, 3, 3)),
            "proj": np.zeros((count, 6, 6), np.float32),
            "n_c": np.zeros(count, np.int8),
            "n_ops": np.zeros(count, np.int8),
            "T": np.zeros((count, 3, 3), np.float32),
            "ok": np.zeros(count, bool),
        }
        self.errors, self.large = {}, 0  # identity -> error; labels with |h| > MAX_INDEX

    def add(self, i: int, entry: dict | None, error: str | None) -> None:
        """The entry of structure i (CanonicalIndex.entry), or its error."""
        if entry is None:
            self.errors[str(self.arrays["ids"][i])] = error
            return
        reflections = entry["n"]
        self.large += int((np.abs(entry["hkl"]) > MAX_INDEX).any(1).sum())
        assert np.abs(entry["hkl"]).max() < 128  # fits int8
        for key in ("hkl", "tt", "I"):
            self.arrays[key][i, :reflections] = entry[key]
        self.arrays["n"][i] = reflections
        for key in ENTRY_KEYS:
            self.arrays[key][i] = entry[key]
        self.arrays["ok"][i] = True
