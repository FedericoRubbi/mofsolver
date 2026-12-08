# pattern_batch.py
"""Patterns of B structures with their linker slots and, for training, their reflections."""

from dataclasses import dataclass

import torch


@dataclass
class PatternBatch:
    profile: torch.Tensor | None  # [B, 1351], normalised
    linker_ids: torch.Tensor  # [B, L] rows of the linker table, -1 for empty slots
    linker_counts: torch.Tensor  # [B]
    positions: torch.Tensor | None = None  # [B, K] 2theta of the sticks, zero-padded
    intensities: torch.Tensor | None = None  # [B, K]
    hkl: torch.Tensor | None = None  # [B, K, 3] long
    counts: torch.Tensor | None = None  # [B] live sticks
    cells: torch.Tensor | None = None  # [B, 6]

    def __post_init__(self) -> None:
        assert self.linker_ids.shape[:1] == self.linker_counts.shape
        assert self.profile is None or len(self.profile) == len(self.linker_ids)
