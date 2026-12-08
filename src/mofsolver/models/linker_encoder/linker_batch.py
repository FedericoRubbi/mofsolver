# linker_batch.py
"""Padded batch of linker types: features of both encoder branches and one 3D view per type."""

from dataclasses import dataclass, fields

import torch


@dataclass
class LinkerBatch:
    categorical: torch.Tensor  # [B, N, 5] long
    adjacency: torch.Tensor  # [B, N, N]
    mask: torch.Tensor  # [B, N] bool, real heavy atoms
    descriptors: torch.Tensor  # [B, DESCRIPTOR_DIM]
    atomic_numbers: torch.Tensor  # [B, N] long
    positions: torch.Tensor  # [B, N, 3], centred view (zeros without a view)
    candidates: torch.Tensor  # [B, N] bool
    orbits: torch.Tensor  # [B, N] long, -1 on padding
    distance_targets: torch.Tensor  # [B, DISTANCE_TARGET_DIM]
    has_distance_target: torch.Tensor  # [B] bool
    has_view: torch.Tensor  # [B] bool

    def to(self, device: str | torch.device) -> "LinkerBatch":
        return LinkerBatch(**{field.name: getattr(self, field.name).to(device) for field in fields(self)})
