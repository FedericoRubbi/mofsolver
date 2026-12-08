# denoiser_inputs.py
"""Inputs of the connectivity denoisers: adapters from the frozen linker embeddings (a block feature from the graph
embedding, statistics and attention pooling of the conformer embeddings and descriptors; per-candidate atom features;
learned null vectors where conformers are missing or dropped in training), node and pair features, and the occupancy
of the channel ranks."""

import torch
import torch.nn.functional as F
from torch import nn

from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL
from mofsolver.models.linker_encoder.gathered_embeddings import GatheredEmbeddings
from mofsolver.models.topology.data.coarse_batch import CoarseBatch

from .connectivity_diffusion import MASK

GRAPH, GEOMETRY, ATOM, DESCRIPTORS = 256, 256, 384, 22  # widths of the linker embeddings
PAIR_INPUTS = 3 + 1 + 3 + 3 + 32  # state, fixed, kind, channel counts, channel summary


class DenoiserInputs(nn.Module):
    """Base of the denoisers: build_linker_inputs creates the adapters (called in their construction order)."""

    def build_linker_inputs(self, width: int, atom_width: int) -> None:
        self.conformer_attention = nn.Linear(GEOMETRY, 1)
        self.null_geometry, self.null_candidate_geometry = (
            nn.Parameter(torch.zeros(3 * GEOMETRY)),
            nn.Parameter(torch.zeros(128)),
        )
        layers = [nn.Linear(GRAPH + 3 * GEOMETRY + DESCRIPTORS + 1, 256), nn.SiLU(), nn.Linear(256, width)]
        self.linker_fusion = nn.Sequential(*layers)
        self.null_linker = nn.Parameter(torch.zeros(width))
        self.candidate_projection = nn.Sequential(nn.Linear(ATOM, 128), nn.SiLU(), nn.Linear(128, atom_width))
        self.wildcard_feature = nn.Parameter(torch.zeros(atom_width))
        self.d_atom = atom_width

    def linker_inputs(
        self, linker: GatheredEmbeddings, block_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(block features [B, n, width], candidate features [B, n, K, atom_width] without the wildcard, conformers
        available [B, n])."""
        conformers, count = linker.conformers, linker.n_conformers  # [B, n, 8, 256], [B, n]
        present = torch.arange(conformers.shape[2], device=conformers.device).view(1, 1, -1) < count.unsqueeze(-1)
        weights = present.unsqueeze(-1).float()
        total = weights.sum(2).clamp(min=1)
        mean = (conformers * weights).sum(2) / total
        variance = (((conformers - mean.unsqueeze(2)) ** 2) * weights).sum(2) / total
        scores = self.conformer_attention(conformers).squeeze(-1).masked_fill(~present, -1e9)
        attended = (torch.softmax(scores, 2).unsqueeze(-1) * conformers).sum(2)
        geometry = torch.cat([mean, variance, attended], -1)
        available = count > 0
        if self.training and self.geo_dropout > 0:
            available = available & (torch.rand(available.shape, device=available.device) >= self.geo_dropout)
        has = available.unsqueeze(-1).float()
        geometry = geometry * has + self.null_geometry * (1 - has)
        features = self.linker_fusion(torch.cat([linker.graph, geometry, linker.descriptors, has], -1))
        block = block_mask.unsqueeze(-1).float()
        features = features * block + self.null_linker * (1 - block)
        candidates, valid = (
            linker.candidate_features,
            linker.candidate_valid.unsqueeze(-1).float(),
        )  # [u 256 | vbar 128]
        mean_geometry = (
            candidates[..., 256:] * has.unsqueeze(-1) + self.null_candidate_geometry * (1 - has.unsqueeze(-1)) * valid
        )
        atoms = self.candidate_projection(torch.cat([candidates[..., :256], mean_geometry], -1)) * valid
        return features, atoms, available

    def channel_atoms(self, atoms: torch.Tensor, channel_counts: torch.Tensor, width: int) -> torch.Tensor:
        """[B, n, K, atom_width]: the candidate features, the wildcard feature at rank K - 1, zeros beyond K."""
        ranks = torch.arange(width, device=atoms.device).view(1, 1, width)
        wildcard = (ranks == (channel_counts - 1).unsqueeze(-1)) & (channel_counts > 0).unsqueeze(-1)
        return torch.where(
            wildcard.unsqueeze(-1), self.wildcard_feature.expand(*wildcard.shape, self.d_atom), atoms[..., :width, :]
        )

    def node_features(self, batch: CoarseBatch, linker: torch.Tensor) -> list[torch.Tensor]:
        """The node inputs [B, n, .]: element, role, linker, log block size, log(1 + K)."""
        size = torch.log(batch.block_sizes.float().clamp(min=1))[..., None]
        return [
            self.element_embedding(batch.atomic_numbers.clamp(0, 100)),
            self.role_embedding(batch.roles),
            linker,
            self.size_projection(size),
            self.channel_count_projection(torch.log1p(batch.channel_counts.float())[..., None]),
        ]

    def pair_features(
        self, state: torch.Tensor, channels: torch.Tensor, batch: CoarseBatch, atoms: torch.Tensor | None
    ) -> torch.Tensor:
        """[B, n, n, PAIR_INPUTS]: one-hot state, fixed, kind (ordinary, metal-block, fixed), the fractions of bonded,
        absent and masked channels and a summary of the channels with the atom features of their candidates."""
        mb = batch.metal_block_mask
        kind = torch.stack((batch.free_mask & ~mb, mb, ~batch.free_mask), -1).float()
        E = torch.stack((state == 0, state == 1, state == MASK), -1).float()  # noqa: N806
        E = torch.cat((E, batch.fixed_mask.unsqueeze(-1).float(), kind), -1)  # noqa: N806
        if atoms is None:
            size, n = state.shape[:2]
            counts, summary = (
                torch.zeros((size, n, n, 3), device=E.device),
                torch.zeros((size, n, n, 32), device=E.device),
            )
            return torch.cat((E, counts, summary), -1)
        size, n, _, width = channels.shape
        valid = channels >= 0
        one_hot = F.one_hot(channels.clamp(min=0), 3).float() * valid.unsqueeze(-1)  # [B, n, n, K, 3]
        valid_count = valid.sum(-1, keepdim=True).float().clamp(min=1)
        counts = (
            torch.stack(((channels == 1).sum(-1), (channels == 0).sum(-1), (channels == MASK).sum(-1)), -1).float()
            / valid_count
        )
        block = batch.roles == ROLE_BLOCK
        at_column = atoms.unsqueeze(1).expand(size, n, n, width, self.d_atom)  # the block is node j
        at_row = atoms.unsqueeze(2).expand(size, n, n, width, self.d_atom)  # the block is node i
        pair_atoms = torch.where(block.view(size, 1, n, 1, 1), at_column, at_row)
        messages = self.channel_message(torch.cat((one_hot, pair_atoms), -1)) * valid.unsqueeze(-1).float()
        return torch.cat((E, counts, messages.sum(3) / valid_count.sqrt()), -1)

    def metal_block_pairs(self, batch: CoarseBatch, channels: torch.Tensor, metal_hidden: torch.Tensor) -> tuple:
        """(batch, metal, block indices of the pairs with channels, their one-hot states [P, K, 3], validity [P, K],
        own occupancy messages [P, K, 32], the messages of the other metals [P, K, 32])."""
        block = batch.roles == ROLE_BLOCK
        pairs = batch.metal_block_mask & (batch.roles == ROLE_METAL).unsqueeze(-1) & block.unsqueeze(1)  # metal at i
        b, metal, linker = torch.where(pairs)
        size, n, _, width = channels.shape
        state = channels[b, metal, linker]
        valid = state >= 0
        one_hot = F.one_hot(state.clamp(min=0), 3).float() * valid.unsqueeze(-1)
        own = metal_hidden(b, metal)
        message = (
            self.occupancy_message(torch.cat((one_hot, own.unsqueeze(1).expand(-1, width, -1)), -1))
            * valid.unsqueeze(-1).float()
        )
        occupancy = torch.zeros((size, n, width, message.shape[-1]), device=channels.device)
        occupancy.index_put_((b, linker), message, accumulate=True)  # sum over the metals of every block rank
        return b, metal, linker, one_hot, valid, own, occupancy[b, linker] - message
