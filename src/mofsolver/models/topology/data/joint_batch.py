# joint_batch.py
"""The batch of Topology MiDi: the coarse batch plus the donor points of the rows of the points cache
(joint_<split>.npy: pts, sub_block, sub_rank, sub_z)."""

from collections.abc import Callable

import numpy as np
import torch

from .coarse_batch import CoarseBatch


def joint_batch(rows: list[dict], type_index: dict | None, relations: Callable | None) -> CoarseBatch:
    batch = CoarseBatch.of(rows, type_index, True, relations)
    size, n = batch.atomic_numbers.shape
    width = batch.channels.shape[-1]
    s = max([len(r["sub_block"]) for r in rows] + [1])
    batch.donor_blocks = torch.full((size, s), -1, dtype=torch.long)
    batch.donor_ranks = torch.full((size, s), -1, dtype=torch.long)
    batch.donor_atomic_numbers = torch.zeros((size, s), dtype=torch.long)
    batch.donor_mask = torch.zeros((size, s), dtype=torch.bool)
    batch.donor_index = torch.full((size, n, width), -1, dtype=torch.long)
    batch.points = torch.zeros((size, n + s, 3), dtype=torch.float32)
    batch.point_mask = torch.zeros((size, n + s), dtype=torch.bool)
    for k, row in enumerate(rows):
        m, donors = len(row["z"]), len(row["sub_block"])
        points = torch.from_numpy(np.asarray(row["pts"], np.float32))  # [m + donors, 3]
        batch.points[k, :m], batch.points[k, n : n + donors] = points[:m], points[m : m + donors]
        batch.point_mask[k, :m] = True
        batch.point_mask[k, n : n + donors] = True
        blocks = torch.from_numpy(np.asarray(row["sub_block"], np.int64))
        ranks = torch.from_numpy(np.asarray(row["sub_rank"], np.int64))
        batch.donor_blocks[k, :donors], batch.donor_ranks[k, :donors] = blocks, ranks
        batch.donor_atomic_numbers[k, :donors] = torch.from_numpy(np.asarray(row["sub_z"], np.int64))
        batch.donor_mask[k, :donors] = True
        if donors:
            batch.donor_index[k, blocks, ranks] = n + torch.arange(donors)
    return batch
