# linker_embeddings.py
"""Frozen linker embeddings written by EmbeddingWriter, gathered for the building blocks of a batch of Topology MiDi."""

from pathlib import Path

import numpy as np
import torch

from .gathered_embeddings import GatheredEmbeddings


class LinkerEmbeddings:
    """`row_of[identity]` is the row of a type, as `collate(type_index=...)` expects it. With store='cpu' the tables
    stay in host memory and only the gathered batch moves to the device (an evaluation next to a training run)."""

    def __init__(self, path: str | Path, device: str = "cuda", store: str = "same") -> None:
        table = np.load(path, allow_pickle=True)
        self.ids = [str(identity) for identity in table["ids"]]
        self.row_of = {identity: k for k, identity in enumerate(self.ids)}
        self.store = "cpu" if store == "cpu" else device
        self.device = device

        def tensor(name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.from_numpy(np.asarray(table[name])).to(device=self.store, dtype=dtype)

        self.graph, self.descriptors, self.conformers = tensor("h2d"), tensor("desc"), tensor("g")
        self.n_conformers, self.channels = tensor("n_conf", torch.long), tensor("K", torch.long)
        self.candidate_offset, self.candidates = tensor("cand_offset", torch.long), tensor("cand")

    def gather(self, type_index: torch.Tensor, block_channels: torch.Tensor, max_channels: int) -> GatheredEmbeddings:
        """type_index [b, n] row of the type of every node (-1 for non-block nodes); block_channels [b, n] its K."""
        assert type_index.shape == block_channels.shape
        device = type_index.device
        type_index = type_index.to(self.store)
        rows = type_index.clamp(min=0)  # [b, n]
        is_block = type_index >= 0  # [b, n]
        block = is_block.unsqueeze(-1).float()  # [b, n, 1]
        ranks = torch.arange(max_channels, device=self.store).view(1, 1, max_channels)
        valid = (ranks < (block_channels.to(self.store) - 1).unsqueeze(-1)) & is_block.unsqueeze(-1)  # [b, n, Kmax]
        candidate_rows = (self.candidate_offset[rows].unsqueeze(-1) + ranks).clamp(max=max(0, len(self.candidates) - 1))
        gathered = GatheredEmbeddings(
            graph=self.graph[rows] * block,
            descriptors=self.descriptors[rows] * block,
            conformers=self.conformers[rows] * block.unsqueeze(-1),
            n_conformers=self.n_conformers[rows] * is_block,
            candidate_features=self.candidates[candidate_rows] * valid.unsqueeze(-1).float(),
            candidate_valid=valid,
        )
        return GatheredEmbeddings(*(tensor.to(device) for tensor in gathered))
