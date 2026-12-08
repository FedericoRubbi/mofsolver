# linker_table.py
"""Conformers of every linker type (lig/linkers.npz) and the atoms each rotatable torsion moves (lig/branches.npz),
kept in CPU memory in their stored dtypes; the rows of a batch are moved to its device."""

from pathlib import Path

import numpy as np
import torch

from mofsolver import paths

DTYPES = {"conf": torch.float32, "conf_z": torch.long, "conf_n": torch.long, "tors": torch.long}
TORSION_DTYPES = {"branch": torch.uint8, "n_usable": torch.long}


class LinkerTable:
    """conf [T, K, A, 3] conformers, conf_z [T, A] atomic numbers, conf_n [T] atoms, tors [T, 24, 4] torsion
    quadruples; with torsions, branch [T, 24, A] moved atoms and n_usable [T] usable torsions."""

    def __init__(self, directory: Path | None = None, torsions: bool = True) -> None:
        directory = directory or paths.lattice() / "lig"
        stored = np.load(directory / "linkers.npz", allow_pickle=True)
        self.arrays = {key: torch.from_numpy(np.ascontiguousarray(stored[key])) for key in DTYPES}
        self.dtypes = dict(DTYPES)
        if torsions:
            branches = np.load(directory / "branches.npz", allow_pickle=False)
            self.arrays.update({key: torch.from_numpy(np.ascontiguousarray(branches[key])) for key in TORSION_DTYPES})
            self.dtypes.update(TORSION_DTYPES)
        self.conformers = self.arrays["conf"].shape[1]

    def __len__(self) -> int:
        return len(self.arrays["conf"])

    def rows(self, linker_ids: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """(the rows of the distinct linkers, on the device of linker_ids, in compute dtypes; linker_ids remapped to
        them). Empty slots (-1) map to the row of linker 0."""
        distinct, remapped = torch.unique(linker_ids.clamp(min=0), return_inverse=True)
        rows = distinct.cpu()
        device = linker_ids.device
        table = {
            key: values[rows].to(device, non_blocking=True).to(self.dtypes[key]) for key, values in self.arrays.items()
        }
        return table, remapped.view_as(linker_ids)
