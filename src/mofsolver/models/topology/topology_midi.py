# topology_midi.py
"""Topology MiDi (thesis, Section 'Topology MiDi'): the joint denoiser of the coarse connectivity and of the points
(coarse nodes and candidate donors), with a clock for each; the score of the coordinates comes from the displacement
of the points through the transformer."""

import torch
from torch import nn

from mofsolver.core.representation.coarse.cell_geometry import cell_features, matrix_from_parameters
from mofsolver.core.representation.coarse.roles import RELATION_CLASSES, ROLE_BLOCK, ROLE_DONOR
from mofsolver.models.linker_encoder.gathered_embeddings import GatheredEmbeddings
from mofsolver.models.nn.equivariant.periodic_geometry import PeriodicGeometry
from mofsolver.models.nn.graph_transformer.transformer import GraphTransformer
from mofsolver.models.topology.data.coarse_batch import CoarseBatch
from mofsolver.models.topology.data.point_pairs import POINT_PAIR_INPUTS, point_pairs

from .channel_decoder import ChannelDecoder
from .denoiser_inputs import PAIR_INPUTS
from .sequential_model import SequentialModel


class TopologyMiDi(SequentialModel):
    """Built as the sequential model whose role embedding (a fourth role, the donor point), transformer (with the
    coordinate stream and layer checkpointing) and channel decoder (with a geometric token) are replaced, so that a
    seeded initialisation is that of the published model."""

    def __init__(
        self,
        steps: int = 500,
        dx: int = 256,
        de: int = 128,
        dy: int = 256,
        layers: int = 12,
        heads: int = 8,
        dropout: float = 0.1,
        geo_dropout: float = 0.3,
        w_ord: float = 1.0,
        w_chan: float = 1.0,
        w_mb: float = 1.0,
        d_lig: int = 64,
        d_atom: int = 32,
        pos_update: str = "se3norm",
        node_head: bool = False,
        n_freq: int = 3,
        n_rbf: int = 16,
        vel_scale: float = 0.1,
    ) -> None:
        sizes = {"dx": dx, "de": de, "dy": dy, "layers": layers, "heads": heads, "d_lig": d_lig, "d_atom": d_atom}
        weights = {"w_ord": w_ord, "w_chan": w_chan, "w_mb": w_mb}
        super().__init__(steps=steps, dropout=dropout, donors=True, geo_dropout=geo_dropout, **sizes, **weights)
        self.role_embedding = nn.Embedding(4, 8)
        self.coordinate_time_embedding = nn.Embedding(steps + 1, 32)
        self.relation_embedding = nn.Embedding(RELATION_CLASSES, 8)
        hidden = {
            "dx": dx,
            "de": de,
            "dy": dy,
            "n_head": heads,
            "dim_ffX": 2 * dx,
            "dim_ffE": 2 * de,
            "dim_ffy": 2 * dy,
        }
        inputs = {"X": 32 + 8 + d_lig + 8 + 8 + d_atom, "E": PAIR_INPUTS + POINT_PAIR_INPUTS, "y": 128}
        geometry = PeriodicGeometry(frequencies=n_freq, radial=n_rbf)
        self.net = GraphTransformer(
            inputs,
            layers,
            {"X": 256, "E": 128, "y": 256, "pos": 64},
            hidden,
            {"X": 1, "E": 2},
            geometry,
            dropout=dropout,
            vel_scale=vel_scale,
            pos_update=pos_update,
            node_head=node_head,
            checkpoint_layers=True,
        )
        self.geometry_token = nn.Linear(de, 32)  # hidden state of the pair (metal, donor point) -> channel token
        self.channel_decoder = ChannelDecoder(context=de + dx + dx, atom=d_atom + 32, occupancy=32, dropout=dropout)

    def point_inputs(self, batch: CoarseBatch, linker: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
        """Node inputs [B, n + s, .] of the coarse nodes and of the donor points (role ROLE_DONOR, the features of their
        block and of their candidate, atoms [B, n, K, .])."""
        size, n = batch.roles.shape
        s, device = batch.donor_blocks.shape[1], batch.roles.device
        coarse = torch.cat(self.node_features(batch, linker) + [torch.zeros((size, n, self.d_atom), device=device)], -1)
        rows = torch.arange(size, device=device).unsqueeze(1)
        block, rank = batch.donor_blocks.clamp(min=0), batch.donor_ranks.clamp(min=0)
        donors = [
            self.element_embedding(batch.donor_atomic_numbers.clamp(0, 100)),
            self.role_embedding(torch.full_like(batch.donor_blocks, ROLE_DONOR)),
            linker[rows, block],
            self.size_projection(torch.zeros((size, s, 1), device=device)),
            self.channel_count_projection(torch.zeros((size, s, 1), device=device)),
            atoms[rows, block, rank],
        ]
        return torch.cat((coarse, torch.cat(donors, -1) * batch.donor_mask.unsqueeze(-1).float()), 1)

    def forward(
        self,
        state: torch.Tensor,
        channels: torch.Tensor,
        batch: CoarseBatch,
        time: torch.Tensor,
        coordinate_time: torch.Tensor,
        linker: GatheredEmbeddings,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """state [B, n, n], channels [B, n, n, K] (coarse), clocks [B], noisy points [B, N, 3] -> ordinary logits
        [B, n, n, 2], channel logits [B, n, n, K, 2], score [B, N, 3]."""
        n, width = batch.roles.shape[1], channels.shape[-1]
        block = batch.roles == ROLE_BLOCK
        linker_features, candidate_atoms, _ = self.linker_inputs(linker, block)
        atoms = self.channel_atoms(candidate_atoms, batch.channel_counts, width)
        X = self.point_inputs(batch, linker_features, candidate_atoms)  # noqa: N806
        E = point_pairs(self.pair_features(state, channels, batch, atoms), channels, batch, self.relation_embedding)  # noqa: N806
        cell = batch.cells
        time_features = (
            self.time_embedding(time),
            self.cell_projection(cell_features(cell)),
            self.coordinate_time_embedding(coordinate_time),
        )
        y = torch.cat((*time_features, torch.zeros((len(cell), 32), device=points.device)), -1)
        out = self.net(X, E, y, points, matrix_from_parameters(cell), batch.point_mask, use_coords=True)
        X_hid, E_hid = out.X_hid[:, :n], out.E_hid  # noqa: N806
        channel_logits = torch.zeros((*channels.shape, 2), device=points.device)
        b, metal, linker_node, one_hot, valid, own, others = self.metal_block_pairs(
            batch, channels, lambda i, j: X_hid[i, j]
        )
        if len(b):
            point = batch.donor_index[b, linker_node]  # [P, K] point index of every candidate, -1 for none
            present = (point >= 0).unsqueeze(-1).float()
            pair_hidden = E_hid[b.unsqueeze(1), metal.unsqueeze(1), point.clamp(min=0)] * present
            tokens = torch.cat((atoms[b, linker_node], self.geometry_token(pair_hidden) * present, one_hot, others), -1)
            context = torch.cat((E_hid[b, metal, linker_node], own, X_hid[b, linker_node]), -1)
            logits = self.channel_decoder(tokens, context, batch.candidate_relations[b, linker_node], valid)
            channel_logits[b, metal, linker_node] = logits
            channel_logits[b, linker_node, metal] = logits
        return out.E[:, :n, :n], channel_logits, out.pos
