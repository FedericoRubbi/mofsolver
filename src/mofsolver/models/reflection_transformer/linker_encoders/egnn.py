# egnn.py
"""E(n)-equivariant graph network (Satorras et al. 2021) over the atoms of a linker, the alternative linker encoder
(--lig-enc egnn): messages depend on a pair through |r_ij|^2 only, coordinates are updated along r_ij, and the readout
uses the invariant node features."""

import torch
from torch import nn

from mofsolver.models.nn.segments import edges_within_segments, segment_mean_max, segment_sizes
from mofsolver.models.reflection_transformer.data.linker_geometry import PackedLinkers

from .atom_embedding import AtomEmbedding


class EGNN(nn.Module):
    def __init__(self, width: int = 96, layers: int = 4, output: int = 128, cutoff: float = 5.0) -> None:
        super().__init__()
        self.atom_embedding = AtomEmbedding(width)
        self.cutoff, self.output = cutoff, output
        self.edge_mlps, self.node_mlps, self.coordinate_mlps = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            self.edge_mlps.append(
                nn.Sequential(nn.Linear(2 * width + 1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
            )
            self.node_mlps.append(nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width)))
            self.coordinate_mlps.append(nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)))
        self.readout = nn.Sequential(nn.Linear(2 * width, output), nn.SiLU(), nn.Linear(output, output))

    def forward(self, linkers: PackedLinkers) -> torch.Tensor:
        """-> [slots, output]."""
        atoms, positions, segments, count = linkers.atomic_numbers, linkers.positions, linkers.segments, linkers.count
        if atoms.numel() == 0:
            return torch.zeros(count, self.output, device=positions.device)
        features = self.atom_embedding(atoms, segments, linkers.atom_counts)  # [N, D]
        source, destination = edges_within_segments(positions, segment_sizes(segments, count), self.cutoff)
        coordinates = positions
        for edge_mlp, node_mlp, coordinate_mlp in zip(
            self.edge_mlps, self.node_mlps, self.coordinate_mlps, strict=True
        ):
            relative = coordinates[source] - coordinates[destination]  # [E, 3]
            squared = (relative * relative).sum(-1, keepdim=True)
            messages = edge_mlp(torch.cat([features[source], features[destination], squared], -1))
            aggregated = torch.zeros_like(features).index_add_(0, destination, messages)
            # x_i += sum_j phi(m_ij) r_ij / (|r_ij| + 1 A), normalised for stability
            step = coordinate_mlp(messages) * relative / ((squared + 1e-8).sqrt() + 1.0)
            coordinates = coordinates + torch.zeros_like(coordinates).index_add_(0, destination, step)
            features = features + node_mlp(torch.cat([features, aggregated], -1))
        return self.readout(segment_mean_max(features, segments, count))
