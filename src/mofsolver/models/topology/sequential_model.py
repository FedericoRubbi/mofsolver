# sequential_model.py
"""The connectivity denoiser of the ablation (the sequential model): Topology MiDi without the coordinate stream. Its
node, pair and channel features are shared with Topology MiDi."""

import torch
from torch import nn

from mofsolver.core.representation.coarse.cell_geometry import cell_features, matrix_from_parameters
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK
from mofsolver.models.linker_encoder.gathered_embeddings import GatheredEmbeddings
from mofsolver.models.nn.equivariant.periodic_geometry import PeriodicGeometry
from mofsolver.models.nn.graph_transformer.transformer import GraphTransformer
from mofsolver.models.topology.data.coarse_batch import CoarseBatch

from .channel_decoder import ChannelDecoder
from .denoiser_inputs import PAIR_INPUTS, DenoiserInputs


class SequentialModel(DenoiserInputs):
    def __init__(
        self,
        steps: int = 500,
        max_z: int = 100,
        dx: int = 256,
        de: int = 128,
        dy: int = 256,
        layers: int = 12,
        heads: int = 8,
        dropout: float = 0.1,
        donors: bool = True,
        geo_dropout: float = 0.3,
        w_ord: float = 1.0,
        w_chan: float = 1.0,
        w_mb: float = 1.0,
        d_lig: int = 64,
        d_atom: int = 32,
    ) -> None:
        super().__init__()
        self.steps, self.donors, self.geo_dropout = steps, donors, geo_dropout
        self.w_ord, self.w_chan, self.w_mb = float(w_ord), float(w_chan), float(w_mb)  # positive-class weights
        self.element_embedding, self.role_embedding = nn.Embedding(max_z + 1, 32), nn.Embedding(3, 8)
        self.size_projection, self.channel_count_projection = nn.Linear(1, 8), nn.Linear(1, 8)
        self.time_embedding, self.cell_projection = nn.Embedding(steps + 1, 32), nn.Linear(7, 32)
        self.build_linker_inputs(d_lig, d_atom)
        self.channel_message = nn.Sequential(nn.Linear(3 + d_atom, 64), nn.SiLU(), nn.Linear(64, 32))
        hidden = {
            "dx": dx,
            "de": de,
            "dy": dy,
            "n_head": heads,
            "dim_ffX": 2 * dx,
            "dim_ffE": 2 * de,
            "dim_ffy": 2 * dy,
        }
        inputs = {"X": 32 + 8 + d_lig + 8 + 8, "E": PAIR_INPUTS, "y": 128}
        mlp = {"X": 256, "E": 128, "y": 256, "pos": 64}
        self.net = GraphTransformer(
            inputs, layers, mlp, hidden, {"X": 1, "E": 2}, PeriodicGeometry(), dropout=dropout, pos_update="frozen"
        )
        self.occupancy_message = nn.Sequential(nn.Linear(3 + dx, 64), nn.SiLU(), nn.Linear(64, 32))
        self.channel_decoder = ChannelDecoder(context=de + dx + dx, atom=d_atom, occupancy=32, dropout=dropout)

    def forward(
        self,
        state: torch.Tensor,
        channels: torch.Tensor,
        batch: CoarseBatch,
        time: torch.Tensor,
        linker: GatheredEmbeddings,
    ) -> tuple:
        """state [B, n, n], channels [B, n, n, K] (0/1/MASK, -1 where none), time [B] -> ordinary logits [B, n, n, 2],
        channel logits [B, n, n, K, 2] (zero where no channel)."""
        width = channels.shape[-1]
        block = batch.roles == ROLE_BLOCK
        linker_features, atoms, _ = self.linker_inputs(linker, block)
        atoms = self.channel_atoms(atoms, batch.channel_counts, width) if self.donors else None
        X = torch.cat(self.node_features(batch, linker_features), -1)  # noqa: N806
        E = self.pair_features(state, channels, batch, atoms)  # noqa: N806
        cell = batch.cells
        y = torch.cat(
            (
                self.time_embedding(time),
                self.cell_projection(cell_features(cell)),
                torch.zeros((len(cell), 64), device=E.device),
            ),
            -1,
        )
        out = self.net(X, E, y, batch.fractional, matrix_from_parameters(cell), batch.node_mask, use_coords=False)
        channel_logits = torch.zeros((*channels.shape, 2), device=E.device)
        if self.donors:
            b, metal, linker_node, one_hot, valid, own, others = self.metal_block_pairs(
                batch, channels, lambda i, j: out.X_hid[i, j]
            )
            if len(b):
                tokens = torch.cat((atoms[b, linker_node], one_hot, others), -1)
                context = torch.cat((out.E_hid[b, metal, linker_node], own, out.X_hid[b, linker_node]), -1)
                logits = self.channel_decoder(tokens, context, batch.candidate_relations[b, linker_node], valid)
                channel_logits[b, metal, linker_node] = logits
                channel_logits[b, linker_node, metal] = logits
        return out.E, channel_logits
