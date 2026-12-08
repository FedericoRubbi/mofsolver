# conformer_table.py
"""Conformers of all linker types, stored as one npz: ids, offsets, n_conf, n_heavy, status, ff and the stacked
coordinates."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .conformers import Conformers


class ConformerTable:
    """identity -> Conformers. The coordinates of type i are rows offsets[i] .. offsets[i] + n_conf[i] * n_heavy[i] of
    `coords`."""

    def __init__(self, entries: dict[str, Conformers] | None = None) -> None:
        self.entries = entries or {}

    @classmethod
    def load(cls, paths: Iterable[str | Path]) -> "ConformerTable":
        """The union of the given files; a missing file contributes nothing."""
        entries = {}
        for path in paths:
            if not Path(path).exists():
                continue
            table = np.load(path, allow_pickle=True)
            coordinates = table["coords"]  # read once: every access to an npz key reads the whole array
            columns = zip(
                table["ids"],
                table["offsets"],
                table["n_conf"],
                table["n_heavy"],
                table["status"],
                table["ff"],
                strict=True,
            )
            for identity, offset, n, n_heavy, status, force_field in columns:
                stacked = np.array(coordinates[offset : offset + n * n_heavy]).reshape(n, n_heavy, 3) if n else None
                entries[str(identity)] = Conformers(stacked, int(n), str(status), str(force_field))
        return cls(entries)

    def coordinates(self, identity: str) -> np.ndarray | None:
        """[n_conformers, n_heavy, 3], or None when the type has no conformer."""
        entry = self.entries.get(identity)
        return entry.coordinates if entry is not None and entry.n_conformers else None

    def save(self, path: str | Path) -> None:
        identities = sorted(self.entries)
        offsets, n_conformers, n_heavy, coordinates = [], [], [], []
        offset = 0
        for identity in identities:
            entry = self.entries[identity]
            heavy = int(entry.coordinates.shape[1]) if entry.coordinates is not None and entry.n_conformers else 0
            offsets.append(offset)
            n_conformers.append(entry.n_conformers)
            n_heavy.append(heavy)
            if entry.n_conformers:
                coordinates.append(np.asarray(entry.coordinates, np.float32).reshape(-1, 3))
                offset += entry.n_conformers * heavy
        np.savez(
            path,
            ids=np.asarray(identities),
            offsets=np.asarray(offsets),
            n_conf=np.asarray(n_conformers),
            n_heavy=np.asarray(n_heavy),
            status=np.asarray([self.entries[i].status for i in identities]),
            ff=np.asarray([self.entries[i].force_field for i in identities]),
            coords=np.concatenate(coordinates) if coordinates else np.zeros((0, 3), np.float32),
        )
