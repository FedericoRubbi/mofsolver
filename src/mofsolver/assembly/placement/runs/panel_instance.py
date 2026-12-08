# panel_instance.py
"""An instance of a panel with what the placement needs: the decomposed reference, the predicted cell and the linker
of every atom."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from ase.geometry import cellpar_to_cell

from mofsolver.core.chemistry.linkers.dataset_registry import dataset_registry
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK
from mofsolver.core.representation.decoration.deposited_reference import DepositedReference
from mofsolver.utils.io.record_store import RecordStore


def read_panel(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())["panel"]


def ligand_membership(row: dict, registry: LinkerRegistry) -> np.ndarray:
    """[N] the block of every atom in expansion order, -1 for explicit atoms."""
    membership = []
    for u, role in enumerate(row["role"]):
        membership += [u] * len(registry.types[row["block_id"][u]]["z"]) if role == ROLE_BLOCK else [-1]
    return np.asarray(membership)


class PanelInstance(NamedTuple):
    reference: DepositedReference
    predicted_lattice: np.ndarray | None  # [3, 3] from the cell parameters of the lattice stage
    ligand_of: np.ndarray  # [N]

    @classmethod
    def load(cls, entry: dict) -> "PanelInstance":
        split, index = entry["sample_id"].split(":")
        record = RecordStore(split).read(int(index))
        reference = DepositedReference.of(record, split, int(index), dataset_registry())
        cell = entry.get("cell_pred")
        predicted = np.asarray(cellpar_to_cell(np.asarray(cell, float)), float) if cell else None
        return cls(reference, predicted, ligand_membership(reference.row, dataset_registry()))

    def lattice(self, cell: str) -> np.ndarray | None:
        """The deposited ('true') or the predicted ('pred') cell."""
        return self.reference.lattice if cell == "true" else self.predicted_lattice
