# coarse_batch.py
"""Coarse rows of B structures as tensors, padded to n nodes; for Topology MiDi also the donor points (candidate donors
of the blocks), padded to s, on the node axis [coarse | donors] of N = n + s points."""

from collections.abc import Callable
from dataclasses import dataclass, fields

import numpy as np
import torch

from mofsolver.core.representation.coarse.roles import RELATION_PAD, ROLE_BLOCK, ROLE_INORGANIC, ROLE_METAL

PAIR_FIELDS = (("fixed_mask", "fixed_mask"), ("free_mask", "free_mask"), ("metal_block_mask", "mb_mask"))
PAIR_FIELDS += (("fixed_values", "fixed_value"), ("adjacency", "adjacency"))


@dataclass
class CoarseBatch:
    """Channels are dense on both orientations of every metal-block pair: 0/1 clean, -1 where no channel exists."""

    rows: list[dict]
    donors: bool
    atomic_numbers: torch.Tensor  # [B, n]
    roles: torch.Tensor  # [B, n]
    ligand_instances: torch.Tensor  # [B, n], -2 on padding
    block_sizes: torch.Tensor  # [B, n]
    channel_counts: torch.Tensor  # [B, n] K of every block
    type_rows: torch.Tensor  # [B, n] rows of the linker embeddings, -1 when absent
    node_mask: torch.Tensor  # [B, n]
    fractional: torch.Tensor  # [B, n, 3]
    lattice: torch.Tensor  # [B, 3, 3]
    true_cells: torch.Tensor  # [B, 6]
    cells: torch.Tensor  # [B, 6] the cells the models read (predicted, or true)
    fixed_mask: torch.Tensor  # [B, n, n]
    free_mask: torch.Tensor  # [B, n, n]
    metal_block_mask: torch.Tensor  # [B, n, n]
    fixed_values: torch.Tensor  # [B, n, n]
    adjacency: torch.Tensor  # [B, n, n]
    channels: torch.Tensor  # [B, n, n, Kmax]
    candidate_relations: torch.Tensor  # [B, n, Kmax, Kmax]
    donor_blocks: torch.Tensor | None = None  # [B, s] block of every donor point, -1 on padding
    donor_ranks: torch.Tensor | None = None  # [B, s]
    donor_atomic_numbers: torch.Tensor | None = None  # [B, s]
    donor_mask: torch.Tensor | None = None  # [B, s]
    donor_index: torch.Tensor | None = None  # [B, n, Kmax] point index of donor (block, rank), -1 when none
    points: torch.Tensor | None = None  # [B, N, 3] fractional
    point_mask: torch.Tensor | None = None  # [B, N]

    def to(self, device: torch.device) -> "CoarseBatch":
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                setattr(self, field.name, value.to(device))
        return self

    @classmethod
    def of(
        cls, rows: list[dict], type_index: dict | None = None, donors: bool = True, relations: Callable | None = None
    ) -> "CoarseBatch":
        """type_index: linker type -> row of the linker embeddings; relations: type -> [K, K] relation classes."""
        size, n = len(rows), max(len(r["z"]) for r in rows)
        width = max([int(r["block_K"].max()) for r in rows] + [1]) if donors else 1
        pair = {name: torch.zeros((size, n, n), dtype=torch.bool) for name, _ in PAIR_FIELDS[:3]}
        pair |= {name: torch.zeros((size, n, n), dtype=torch.long) for name, _ in PAIR_FIELDS[3:]}
        nodes = {"dtype": torch.long}
        batch = cls(
            rows=rows,
            donors=donors,
            atomic_numbers=torch.zeros((size, n), **nodes),
            roles=torch.full((size, n), ROLE_INORGANIC, **nodes),
            ligand_instances=torch.full((size, n), -2, **nodes),
            block_sizes=torch.ones((size, n), **nodes),
            channel_counts=torch.zeros((size, n), **nodes),
            type_rows=torch.full((size, n), -1, **nodes),
            node_mask=torch.zeros((size, n), dtype=torch.bool),
            fractional=torch.zeros((size, n, 3)),
            lattice=torch.zeros((size, 3, 3)),
            true_cells=torch.zeros((size, 6)),
            cells=torch.zeros((size, 6)),
            channels=torch.full((size, n, n, width), -1, **nodes),
            candidate_relations=torch.full((size, n, width, width), RELATION_PAD, **nodes),
            **pair,
        )
        for k, row in enumerate(rows):
            batch.fill(k, row, type_index, relations)
        if not donors:
            batch.metal_block_mask = torch.zeros_like(batch.metal_block_mask)  # metal-block pairs are ordinary pairs
        return batch

    def fill(self, k: int, row: dict, type_index: dict | None, relations: Callable | None) -> None:
        m = len(row["z"])
        for name, key in (("atomic_numbers", "z"), ("roles", "role"), ("ligand_instances", "ligand_instance")):
            getattr(self, name)[k, :m] = torch.from_numpy(row[key])
        self.block_sizes[k, :m], self.channel_counts[k, :m] = (
            torch.from_numpy(row["block_size"]),
            torch.from_numpy(row["block_K"]),
        )
        self.node_mask[k, :m] = True
        self.fractional[k, :m], self.lattice[k] = torch.from_numpy(row["frac"]), torch.from_numpy(row["lattice"])
        self.true_cells[k] = torch.from_numpy(row["cell_true"])
        self.cells[k] = torch.from_numpy(row["cell_pred"]) if "cell_pred" in row else torch.from_numpy(row["cell_true"])
        blocks = np.where(row["role"] == ROLE_BLOCK)[0]
        if type_index is not None:
            for i in blocks:
                self.type_rows[k, i] = type_index.get(row["block_id"][i], -1)
        for name, key in PAIR_FIELDS:
            getattr(self, name)[k, :m, :m] = torch.from_numpy(np.asarray(row[key]))
        if not self.donors:
            return
        metals = np.where(row["role"] == ROLE_METAL)[0]
        for block in blocks:
            count = int(row["block_K"][block])
            self.channels[k, metals, block, :count] = 0
            self.channels[k, block, metals, :count] = 0
        for metal, block, rank in row["chan_pos"]:
            self.channels[k, metal, block, rank] = 1
            self.channels[k, block, metal, rank] = 1
        if relations is not None:
            for block in blocks:
                count = int(row["block_K"][block])
                classes = torch.from_numpy(relations(row["block_id"][block]).astype(np.int64))
                self.candidate_relations[k, block, :count, :count] = classes
