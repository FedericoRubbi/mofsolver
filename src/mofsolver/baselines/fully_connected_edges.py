# fully_connected_edges.py
"""The edge list of fully connected graphs batched block-diagonally, in the order torch.block_diag of ones followed by
dense_to_sparse gives it (row-major, self-loops included), without the dense [sum N, sum N] matrix."""

import torch


def fully_connected_edges(num_atoms: torch.Tensor) -> torch.Tensor:
    """num_atoms [B] -> edges [2, sum N^2]."""
    assert num_atoms.dim() == 1
    device = num_atoms.device
    offsets = torch.cumsum(num_atoms, 0) - num_atoms  # first node of every graph  [B]
    graph_of_node = torch.repeat_interleave(torch.arange(num_atoms.shape[0], device=device), num_atoms)  # [N]
    counts = num_atoms[graph_of_node]  # edges leaving every node  [N]
    rows = torch.arange(int(num_atoms.sum()), device=device).repeat_interleave(counts)  # [E]
    starts = torch.cumsum(counts, 0) - counts  # [N]
    ragged = torch.arange(int(counts.sum()), device=device) - starts.repeat_interleave(counts)  # 0..n-1 per node  [E]
    edges = torch.stack([rows, ragged + offsets[graph_of_node].repeat_interleave(counts)])  # [2, E]
    assert edges.shape == (2, int(counts.sum()))
    return edges
