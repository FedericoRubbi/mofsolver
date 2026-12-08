# layer.py
"""One layer of the graph transformer (MiDi's XEyTransformerLayer): the attention block, residual connections with
layer norms and feed-forward networks on nodes, edges and globals, and the position update ('se3norm': MiDi's
normalised displacement; 'gain': a learned scalar; 'frozen': positions unchanged)."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Dropout, LayerNorm, Linear

from mofsolver.models.nn.equivariant.se3_norm import SE3Norm

from .graph_features import GraphFeatures
from .node_edge_block import NodeEdgeBlock

POSITION_UPDATES = ("se3norm", "gain", "frozen")


class XEyTransformerLayer(nn.Module):
    def __init__(
        self,
        dx: int,
        de: int,
        dy: int,
        n_head: int,
        geom_dim: int,
        dim_ffX: int = 2048,  # noqa: N803
        dim_ffE: int = 128,  # noqa: N803
        dim_ffy: int = 2048,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        last_layer: bool = False,
        vel_scale: float = 0.1,
        pos_update: str = "se3norm",
    ) -> None:
        super().__init__()
        assert pos_update in POSITION_UPDATES
        self.self_attn = NodeEdgeBlock(dx, de, dy, n_head, geom_dim, last_layer=last_layer)
        self.linX1, self.linX2 = Linear(dx, dim_ffX), Linear(dim_ffX, dx)  # noqa: N815
        self.normX1, self.normX2 = LayerNorm(dx, eps=layer_norm_eps), LayerNorm(dx, eps=layer_norm_eps)  # noqa: N815
        self.dropoutX1, self.dropoutX2, self.dropoutX3 = Dropout(dropout), Dropout(dropout), Dropout(dropout)  # noqa: N815
        self.pos_update = pos_update
        self.norm_pos1 = SE3Norm(eps=layer_norm_eps, init_weight=vel_scale)
        self.vel_gain = nn.Parameter(torch.full((1,), float(vel_scale)))
        self.linE1, self.linE2 = Linear(de, dim_ffE), Linear(dim_ffE, de)  # noqa: N815
        self.normE1, self.normE2 = LayerNorm(de, eps=layer_norm_eps), LayerNorm(de, eps=layer_norm_eps)  # noqa: N815
        self.dropoutE1, self.dropoutE2, self.dropoutE3 = Dropout(dropout), Dropout(dropout), Dropout(dropout)  # noqa: N815
        self.last_layer = last_layer
        if not last_layer:
            self.lin_y1, self.lin_y2 = Linear(dy, dim_ffy), Linear(dim_ffy, dy)
            self.norm_y1, self.norm_y2 = LayerNorm(dy, eps=layer_norm_eps), LayerNorm(dy, eps=layer_norm_eps)
            self.dropout_y1, self.dropout_y2, self.dropout_y3 = Dropout(dropout), Dropout(dropout), Dropout(dropout)
        self.last_vel = None

    def forward(
        self, features: GraphFeatures, geom_feats: torch.Tensor, direction: torch.Tensor, use_coords: bool
    ) -> GraphFeatures:
        X, E, y, pos, node_mask = features.X, features.E, features.y, features.pos, features.node_mask  # noqa: N806
        newX, newE, new_y, velocity = self.self_attn(X, E, y, geom_feats, direction, node_mask=node_mask)  # noqa: N806
        X = self.normX1(X + self.dropoutX1(newX))  # noqa: N806
        if not use_coords or self.pos_update == "frozen":
            new_pos = pos
        elif self.pos_update == "se3norm":
            new_pos = self.norm_pos1(velocity, node_mask.unsqueeze(-1)) + pos
        else:
            new_pos = self.vel_gain * velocity + pos
        self.last_vel = velocity
        if torch.isnan(new_pos).any():
            raise ValueError("NaN in new_pos")
        E = self.normE1(E + self.dropoutE1(newE))  # noqa: N806
        if not self.last_layer:
            y = self.norm_y1(y + self.dropout_y1(new_y))
        X = self.normX2(X + self.dropoutX3(self.linX2(self.dropoutX2(F.relu(self.linX1(X))))))  # noqa: N806
        E = self.normE2(E + self.dropoutE3(self.linE2(self.dropoutE2(F.relu(self.linE1(E))))))  # noqa: N806
        E = 0.5 * (E + torch.transpose(E, 1, 2))  # noqa: N806
        if not self.last_layer:
            y = self.norm_y2(y + self.dropout_y3(self.lin_y2(self.dropout_y2(F.relu(self.lin_y1(y))))))
        return GraphFeatures(X=X, E=E, y=y, pos=new_pos, node_mask=node_mask).mask()
