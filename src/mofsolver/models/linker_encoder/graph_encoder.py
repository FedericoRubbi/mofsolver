# graph_encoder.py
"""Graph branch of the Contrastive Linker Encoder: GIN layers with a virtual node over the heavy-atom graph."""

import torch
from torch import nn

from mofsolver.models.nn.masked_pooling import MaskedPooling

from .linker_features import CATEGORY_SIZES, DESCRIPTOR_DIM


class GraphEncoder(nn.Module):
    """h_i <- LayerNorm(h_i + MLP((1 + eps_l) h_i + sum_{j ~ i} h_j + g)),  g <- g + MLP(mean_i h_i)   (layer l),

    with g the virtual node. Returns the atom embeddings u [B, N, d] and the type embedding h_2D [B, d] from the pooled
    atoms and the descriptors.
    """

    def __init__(
        self, dim: int = 256, layers: int = 6, dropout: float = 0.1, descriptor_dim: int = DESCRIPTOR_DIM
    ) -> None:
        super().__init__()
        widths = [dim // 2 if k == 0 else dim // 4 for k in range(len(CATEGORY_SIZES))]
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, width) for size, width in zip(CATEGORY_SIZES, widths, strict=True)]
        )
        self.input_projection = nn.Linear(sum(widths), dim)
        self.gin_epsilon = nn.Parameter(torch.zeros(layers))
        self.gin_mlps = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
                for _ in range(layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.virtual_node_mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)) for _ in range(layers)]
        )
        self.pooling = MaskedPooling(dim)
        self.descriptor_mlp = nn.Sequential(nn.Linear(descriptor_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.output_mlp = nn.Sequential(nn.Linear(4 * dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.dim = dim

    def forward(
        self, categorical: torch.Tensor, adjacency: torch.Tensor, mask: torch.Tensor, descriptors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, n, n_categories = categorical.shape
        assert n_categories == len(CATEGORY_SIZES) and adjacency.shape == (batch, n, n) and mask.shape == (batch, n)
        real = mask.unsqueeze(-1)  # [B, N, 1]
        embedded = [embedding(categorical[..., k]) for k, embedding in enumerate(self.embeddings)]
        x = torch.cat(embedded, -1)  # [B, N, sum widths]
        h = self.input_projection(x) * real  # [B, N, d]
        virtual = torch.zeros(batch, self.dim, device=h.device)  # [B, d]
        for k, (mlp, norm, virtual_mlp) in enumerate(
            zip(self.gin_mlps, self.norms, self.virtual_node_mlps, strict=True)
        ):
            neighbours = torch.bmm(adjacency, h)  # [B, N, d]
            h = norm(h + mlp((1 + self.gin_epsilon[k]) * h + neighbours + virtual.unsqueeze(1))) * real  # [B, N, d]
            virtual = virtual + virtual_mlp((h * real).sum(1) / mask.sum(1, keepdim=True).clamp(min=1))  # [B, d]
        pooled = torch.cat([self.pooling(h, mask), self.descriptor_mlp(descriptors)], -1)  # [B, 4d]
        embedding = self.output_mlp(pooled)  # [B, d]
        assert embedding.shape == (batch, self.dim)
        return h, embedding
