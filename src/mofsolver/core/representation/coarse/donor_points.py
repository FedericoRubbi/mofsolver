# donor_points.py
"""Points of a structure (thesis, Section 'Representation', Points): explicit atoms, the heavy-atom centroid of every
block, and its candidate donors, from the decomposition of the record; checked against the coarse row."""

from typing import ClassVar

import numpy as np

from mofsolver.core.chemistry.linkers.dataset_registry import dataset_registry
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.representation.decoration.deposited_reference import DepositedReference
from mofsolver.core.representation.decoration.expansion_order import node_points
from mofsolver.utils.io.record_store import RecordStore

from .roles import ROLE_BLOCK


class DonorPoints:
    """Workers call `start` once (the merged registry)."""

    registry: ClassVar[LinkerRegistry | None] = None

    @classmethod
    def start(cls) -> None:
        cls.registry = dataset_registry()

    @classmethod
    def of(cls, row: dict) -> tuple[str, dict | None, str | None]:
        """(sample id, {pts [n + d, 3] fractional, sub_block, sub_rank, sub_z}, None) or (sample id, None, reason)."""
        split, index = row["sample_id"].split(":")
        try:
            decomposed = DepositedReference.of(RecordStore(split).read(int(index)), split, int(index), cls.registry)
        except Exception as error:  # noqa: BLE001  (every failure drops the structure and is counted by reason)
            return row["sample_id"], None, f"reference:{str(error)[:40]}"
        own = decomposed.row
        same = np.array_equal(own["adjacency"], row["adjacency"]) and np.array_equal(own["z"], row["z"])
        if not (same and list(own["block_id"]) == list(row["block_id"])):
            return row["sample_id"], None, "row_mismatch"
        points, donors = node_points(row, np.asarray(decomposed.positions, float), cls.registry)
        blocks, ranks, elements = [], [], []
        for u in np.where(row["role"] == ROLE_BLOCK)[0]:
            linker = cls.registry.types[row["block_id"][u]]
            assert len(linker["cand"]) == int(row["block_K"][u]) - 1, "K != |candidates| + 1"
            blocks += [u] * len(linker["cand"])
            ranks += list(range(len(linker["cand"])))
            elements += [int(linker["z"][int(atom)]) for atom in linker["cand"]]
        everything = (
            np.concatenate([points, np.concatenate(donors).reshape(-1, 3) if donors else np.zeros((0, 3))]) % 1.0
        )
        out = {"pts": everything.astype(np.float32), "sub_block": np.asarray(blocks, np.int64)}
        return (
            row["sample_id"],
            out | {"sub_rank": np.asarray(ranks, np.int64), "sub_z": np.asarray(elements, np.int64)},
            None,
        )
