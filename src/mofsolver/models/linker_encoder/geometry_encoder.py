# geometry_encoder.py
"""Geometry branch of the Contrastive Linker Encoder: an invariant transformer over the heavy atoms of one 3D view."""

import torch
from torch import nn

from mofsolver.models.nn.gaussian_radial_basis import GaussianRadialBasis
from mofsolver.models.nn.geometry_attention_layer import GeometryAttentionLayer
from mofsolver.models.nn.masked_pooling import MaskedPooling

N_ELEMENTS = 101
N_SHAPE_DESCRIPTORS = 8


class GeometryEncoder(nn.Module):
    """Pair features p_ij = [RBF(|x_i - x_j|) ; W (e_i ; e_j)] depend on distances only, so that the encoder is
    invariant under rotations and translations. Returns atom embeddings v [B, N, d] and the view embedding f_3D [B,
    out]."""

    def __init__(
        self,
        dim: int = 128,
        layers: int = 4,
        heads: int = 4,
        n_radial: int = 32,
        dropout: float = 0.1,
        out: int = 256,
        n_shape: int = N_SHAPE_DESCRIPTORS,
    ) -> None:
        super().__init__()
        self.element_embedding = nn.Embedding(N_ELEMENTS, dim)
        self.radial_basis = GaussianRadialBasis(n_radial)
        self.element_pair_projection = nn.Linear(2 * dim, dim)
        self.layers = nn.ModuleList(
            [GeometryAttentionLayer(dim, heads, n_radial + dim, dropout) for _ in range(layers)]
        )
        self.pooling = MaskedPooling(dim)
        self.shape_mlp = nn.Sequential(nn.Linear(n_shape, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.output_mlp = nn.Sequential(nn.Linear(4 * dim, out), nn.SiLU(), nn.Linear(out, out))
        self.dim = dim

    def forward(
        self, atomic_numbers: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor, candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, n = atomic_numbers.shape
        assert positions.shape == (batch, n, 3) and mask.shape == candidates.shape == (batch, n)
        atoms = self.element_embedding(atomic_numbers) * mask.unsqueeze(-1)  # [B, N, d]
        distances = torch.cdist(positions, positions)  # [B, N, N]
        element_pairs = torch.cat(
            [atoms.unsqueeze(2).expand(-1, -1, n, -1), atoms.unsqueeze(1).expand(-1, n, -1, -1)], -1
        )
        pairs = torch.cat(
            [self.radial_basis(distances), self.element_pair_projection(element_pairs)], -1
        )  # [B, N, N, dp]
        for layer in self.layers:
            atoms = layer(atoms, pairs, mask)  # [B, N, d]
        shape = self.shape_mlp(self.shape_descriptors(positions, mask, candidates))  # [B, d]
        embedding = self.output_mlp(torch.cat([self.pooling(atoms, mask), shape], -1))  # [B, out]
        return atoms, embedding

    @staticmethod
    def shape_descriptors(positions: torch.Tensor, mask: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """[R_g / 5, max distance / 10, candidate distances min, median, max / 10, lambda_2 / lambda_3, lambda_1 /
        lambda_3, log(1 + n_candidates)], with lambda_1 <= lambda_2 <= lambda_3 the principal moments of the real
        atoms."""
        batch, n, _ = positions.shape
        weights = mask.float().unsqueeze(-1)  # [B, N, 1]
        count = weights.sum(1).clamp(min=1)  # [B, 1]
        centre = (positions * weights).sum(1, keepdim=True) / count.unsqueeze(-1)  # [B, 1, 3]
        centred = (positions - centre) * weights  # [B, N, 3]
        gyration = (centred.pow(2).sum(-1).sum(1) / count.squeeze(-1)).sqrt()  # [B]
        distances = torch.cdist(positions, positions)  # [B, N, N]
        real_pairs = mask.unsqueeze(1) & mask.unsqueeze(2)
        largest = distances.masked_fill(~real_pairs, 0).flatten(1).max(1).values  # [B]
        off_diagonal = ~torch.eye(n, dtype=torch.bool, device=positions.device)
        candidate_pairs = candidates.unsqueeze(1) & candidates.unsqueeze(2) & off_diagonal
        candidate_distances = distances.masked_fill(~candidate_pairs, float("nan")).flatten(1)  # [B, N * N]
        quantiles = [
            torch.nan_to_num(torch.nanquantile(candidate_distances, q, dim=1), nan=0.0) for q in (0.0, 0.5, 1.0)
        ]
        covariance = torch.einsum("bni,bnj->bij", centred, centred) / count.unsqueeze(-1)  # [B, 3, 3]
        moments = torch.linalg.eigvalsh(covariance).clamp(min=1e-6)  # [B, 3] ascending
        ratios = torch.stack([moments[:, 1] / moments[:, 2], moments[:, 0] / moments[:, 2]], -1)  # [B, 2]
        descriptors = torch.cat(
            [
                gyration[:, None] / 5,
                largest[:, None] / 10,
                *[q[:, None] / 10 for q in quantiles],
                ratios,
                candidates.float().sum(1, keepdim=True).log1p(),
            ],
            -1,
        )  # [B, 8]
        assert descriptors.shape == (batch, N_SHAPE_DESCRIPTORS)
        return descriptors
