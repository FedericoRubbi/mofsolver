# contrastive_objective.py
"""Pretraining objective of the Contrastive Linker Encoder (thesis, Section 'Contrastive Linker Encoder')."""

import torch
from torch.nn import functional as F

from mofsolver.models.linker_encoder.contrastive_heads import ContrastiveHeads
from mofsolver.models.linker_encoder.geometry_encoder import GeometryEncoder
from mofsolver.models.linker_encoder.graph_encoder import GraphEncoder
from mofsolver.models.linker_encoder.linker_batch import LinkerBatch

MASKED = -1e9
TEMPERATURE_RANGE = (0.01, 1.0)


class ContrastiveObjective:
    """L = L_type + w_atom L_atom + w_dist L_dist:

    L_type  symmetric InfoNCE between the graph and geometry embeddings of the types that have a 3D view;
    L_atom  InfoNCE between atom embeddings of the two branches inside each type, all atoms of the same
            automorphism orbit being positives;
    L_dist  mean squared error of the donor-distance statistics regressed from the graph embedding.
    """

    def __init__(self, atom_weight: float = 0.5, distance_weight: float = 0.1) -> None:
        self.atom_weight = atom_weight
        self.distance_weight = distance_weight

    def __call__(
        self,
        graph_encoder: GraphEncoder,
        geometry_encoder: GeometryEncoder,
        heads: ContrastiveHeads,
        batch: LinkerBatch,
    ) -> tuple[torch.Tensor, dict[str, float], dict]:
        """(total loss, the terms as floats, {'graph_projection', 'temperature'})."""
        graph_atoms, graph_embedding = graph_encoder(batch.categorical, batch.adjacency, batch.mask, batch.descriptors)
        has_view = batch.has_view
        geometry_atoms, geometry_embedding = geometry_encoder(
            batch.atomic_numbers, batch.positions, batch.mask, batch.candidates
        )
        temperature = heads.log_temperature.exp().clamp(*TEMPERATURE_RANGE)
        atom_temperature = heads.log_atom_temperature.exp().clamp(*TEMPERATURE_RANGE)
        graph_projection = F.normalize(heads.graph_projection(graph_embedding), dim=-1)  # [B, p]
        geometry_projection = F.normalize(heads.geometry_projection(geometry_embedding), dim=-1)  # [B, p]
        terms = {}
        if has_view.sum() >= 2:
            terms["graph"] = self.info_nce(graph_projection[has_view], geometry_projection[has_view], temperature)
            graph_atom = F.normalize(heads.graph_atom_projection(graph_atoms), dim=-1)[has_view]  # [B', N, q]
            geometry_atom = F.normalize(heads.geometry_atom_projection(geometry_atoms), dim=-1)[has_view]  # [B', N, q]
            terms["atom"] = self.orbit_info_nce(
                graph_atom, geometry_atom, batch.mask[has_view], batch.orbits[has_view], atom_temperature
            )
        has_target = batch.has_distance_target
        if has_target.any():
            terms["geo"] = F.mse_loss(
                heads.distance_regression(graph_embedding)[has_target], batch.distance_targets[has_target]
            )
        total = (
            terms.get("graph", graph_embedding.sum() * 0)
            + self.atom_weight * terms.get("atom", 0)
            + self.distance_weight * terms.get("geo", 0)
        )
        details = dict(graph_projection=graph_projection, temperature=float(temperature))
        return total, {name: float(value) for name, value in terms.items()}, details

    @staticmethod
    def info_nce(first: torch.Tensor, second: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        """(CE(S, I) + CE(S^T, I)) / 2 with S = A B^T / tau for row-aligned unit vectors A, B [B, d]."""
        similarity = first @ second.t() / temperature  # [B, B]
        targets = torch.arange(len(first), device=first.device)
        return 0.5 * (F.cross_entropy(similarity, targets) + F.cross_entropy(similarity.t(), targets))

    @staticmethod
    def orbit_info_nce(
        first: torch.Tensor, second: torch.Tensor, mask: torch.Tensor, orbits: torch.Tensor, temperature: torch.Tensor
    ) -> torch.Tensor:
        """-log(sum_{j in orbit(i)} exp(s_ij) / sum_j exp(s_ij)) averaged over real atoms, s_ij = a_i . b_j / tau."""
        similarity = torch.einsum("bid,bjd->bij", first, second) / temperature  # [B, N, N]
        valid = mask.unsqueeze(1) & mask.unsqueeze(2)
        positive = (orbits.unsqueeze(1) == orbits.unsqueeze(2)) & valid
        similarity = similarity.masked_fill(~valid, MASKED)
        loss = -(
            torch.logsumexp(similarity.masked_fill(~positive, MASKED), 2) - torch.logsumexp(similarity, 2)
        )  # [B, N]
        return (loss * mask).sum() / mask.sum().clamp(min=1)
