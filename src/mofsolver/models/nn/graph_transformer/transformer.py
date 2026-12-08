# transformer.py
"""Graph transformer with node, edge, global and coordinate streams, after MiDi (Vignac et al. 2023): input MLPs, layers
of XEyTransformerLayer with periodic pair geometry, output MLPs, and the score of the coordinates from the total
displacement. With checkpoint_layers, every layer is recomputed in the backward pass instead of storing its
activations (the dense edge stream exceeds 24 GB on some training batches otherwise); dropout draws are preserved."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from mofsolver.models.nn.equivariant.periodic_geometry import PeriodicGeometry
from mofsolver.models.nn.equivariant.position_mlp import PositionsMLP

from .graph_features import GraphFeatures
from .layer import XEyTransformerLayer


def mlp(sizes: list[int], last_activation: bool) -> nn.Sequential:
    layers = []
    for k, (width, output) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        layers.append(nn.Linear(width, output))
        if last_activation or k < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class GraphTransformer(nn.Module):
    def __init__(
        self,
        input_dims: dict,
        n_layers: int,
        hidden_mlp_dims: dict,
        hidden_dims: dict,
        output_dims: dict,
        geometry: PeriodicGeometry,
        dropout: float = 0.0,
        vel_scale: float = 0.1,
        pos_update: str = "se3norm",
        node_head: bool = False,
        checkpoint_layers: bool = False,
    ) -> None:
        super().__init__()
        self.geometry, self.pos_update, self.node_head, self.checkpoint_layers = (
            geometry,
            pos_update,
            node_head,
            checkpoint_layers,
        )
        self.mlp_in_X = mlp([input_dims["X"], hidden_mlp_dims["X"], hidden_dims["dx"]], True)  # noqa: N815
        self.mlp_in_E = mlp([input_dims["E"], hidden_mlp_dims["E"], hidden_dims["de"]], True)  # noqa: N815
        self.mlp_in_y = mlp([input_dims["y"], hidden_mlp_dims["y"], hidden_dims["dy"]], True)
        layer = {key: hidden_dims[key] for key in ("dx", "de", "dy", "n_head", "dim_ffX", "dim_ffE", "dim_ffy")}
        self.tf_layers = nn.ModuleList(
            [
                XEyTransformerLayer(
                    geom_dim=geometry.dim, dropout=dropout, vel_scale=vel_scale, pos_update=pos_update, **layer
                )
                for _ in range(n_layers)
            ]
        )
        self.mlp_out_node_score = nn.Linear(hidden_dims["dx"], 3) if node_head else None
        self.mlp_out_X = mlp([hidden_dims["dx"], hidden_mlp_dims["X"], output_dims["X"]], False)  # noqa: N815
        self.mlp_out_E = mlp([hidden_dims["de"], hidden_mlp_dims["E"], output_dims["E"]], False)  # noqa: N815
        self.mlp_out_pos = PositionsMLP(hidden_mlp_dims["pos"])

    def layer(
        self, layer: XEyTransformerLayer, features: GraphFeatures, lattice: torch.Tensor, use_coords: bool
    ) -> GraphFeatures:
        size, n = features.X.shape[:2]
        if use_coords:
            geometry, direction = self.geometry(features.pos, lattice)
        else:
            geometry = torch.zeros((size, n, n, self.geometry.dim), device=features.X.device)
            direction = torch.zeros((size, n, n, 3), device=features.X.device)
        if not (self.checkpoint_layers and self.training and torch.is_grad_enabled()):
            return layer(features, geometry, direction, use_coords)

        def run(*inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
            streams = GraphFeatures(*inputs[:4], node_mask=features.node_mask)
            out = layer(streams, inputs[4], inputs[5], use_coords)
            return out.X, out.E, out.y, out.pos, layer.last_vel

        inputs = (features.X, features.E, features.y, features.pos, geometry, direction)
        X, E, y, pos, layer.last_vel = checkpoint(run, *inputs, use_reentrant=False)  # noqa: N806
        return GraphFeatures(X=X, E=E, y=y, pos=pos, node_mask=features.node_mask)

    def forward(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        y: torch.Tensor,
        pos: torch.Tensor,
        lattice: torch.Tensor,
        node_mask: torch.Tensor,  # noqa: N803
        use_coords: bool = True,
    ) -> GraphFeatures:
        """X [B, n, x], E [B, n, n, e], y [B, g], pos [B, n, 3] -> node logits [B, n, 1], edge logits [B, n, n, 2],
        score [B, n, 3] and the final hidden states."""
        n = X.shape[1]
        off_diagonal = (
            (~torch.eye(n, device=X.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(-1).expand(len(X), -1, -1, -1)
        )
        new_E = self.mlp_in_E(E)  # noqa: N806
        new_E = (new_E + new_E.transpose(1, 2)) / 2  # noqa: N806
        features = GraphFeatures(X=self.mlp_in_X(X), E=new_E, y=self.mlp_in_y(y), pos=pos, node_mask=node_mask).mask()
        start = features.pos
        for layer in self.tf_layers:
            features = self.layer(layer, features, lattice, use_coords)
        node_logits = self.mlp_out_X(features.X)
        edge_logits = self.mlp_out_E(features.E) * off_diagonal
        edge_logits = 1 / 2 * (edge_logits + torch.transpose(edge_logits, 1, 2))
        if not use_coords:
            score = torch.zeros_like(pos)
        else:
            displacement = self.tf_layers[-1].last_vel if self.pos_update == "frozen" else features.pos - start
            score = self.mlp_out_pos(displacement, node_mask)
            if (
                self.node_head
            ):  # fractional coordinates carry no rotation symmetry: an invariant-to-vector head is legitimate
                score = score + self.mlp_out_node_score(features.X) * node_mask.unsqueeze(-1)
        out = GraphFeatures(X=node_logits, E=edge_logits, y=y, pos=score, node_mask=node_mask).mask()
        out.X_hid, out.E_hid = features.X, features.E
        return out
