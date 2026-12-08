# tensor_transformer.py
"""Cartesian-tensor transformer over the atoms of a linker (after TensorNet, without spherical harmonics): every atom
carries scalars, C vectors and C rank-2 tensors; the readout uses the scalars only, so that the linker embedding is
invariant under rotations and translations."""

import torch
from torch import nn

from mofsolver.models.nn.segments import edges_within_segments, segment_mean_max, segment_sizes
from mofsolver.models.reflection_transformer.data.linker_geometry import PackedLinkers

from .atom_embedding import AtomEmbedding
from .tensor_block import TensorBlock


class TensorTransformer(nn.Module):
    def __init__(
        self,
        width: int = 96,
        heads: int = 4,
        layers: int = 4,
        channels: int = 8,
        output: int = 128,
        cutoff: float = 6.0,
    ) -> None:
        super().__init__()
        self.atom_embedding = AtomEmbedding(width)
        self.cutoff, self.channels, self.output = cutoff, channels, output
        self.vector_init = nn.Linear(width, channels, bias=False)
        self.blocks = nn.ModuleList([TensorBlock(width, heads, channels) for _ in range(layers)])
        self.readout = nn.Sequential(nn.Linear(2 * width, output), nn.SiLU(), nn.Linear(output, output))

    def forward(self, linkers: PackedLinkers) -> torch.Tensor:
        """-> [slots, output]."""
        atoms, positions, segments, count = linkers.atomic_numbers, linkers.positions, linkers.segments, linkers.count
        if atoms.numel() == 0:
            return torch.zeros(count, self.output, device=positions.device)
        scalars = self.atom_embedding(atoms, segments, linkers.atom_counts)  # [N, D]
        source, destination = edges_within_segments(positions, segment_sizes(segments, count), self.cutoff)
        relative = positions[source] - positions[destination]  # [E, 3]
        distances = relative.norm(dim=-1, keepdim=True)
        directions = relative / distances.clamp_min(1e-8)
        # vectors start from the local geometry, so that they are nonzero from the first block
        vectors = torch.zeros(len(scalars), self.channels, 3, device=positions.device)
        vectors.index_add_(0, destination, self.vector_init(scalars[source]).unsqueeze(-1) * directions.unsqueeze(1))
        tensors = torch.zeros(len(scalars), self.channels, 3, 3, device=positions.device)
        for block in self.blocks:
            scalars, vectors, tensors = block(
                scalars, vectors, tensors, (source, destination), directions, distances, self.cutoff
            )
        return self.readout(segment_mean_max(scalars, segments, count))
