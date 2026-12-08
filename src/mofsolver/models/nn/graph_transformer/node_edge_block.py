# node_edge_block.py
"""Attention block of MiDi (Vignac et al. 2023) with periodic geometry: the edge stream is updated first, scaled by the
node, global and geometric features; the attention scores are rescaled by the edge and geometric features; the global
stream pools nodes, edges and geometry; the position update is a sum of messages along the periodic displacement. The
layer names follow MiDi's reference implementation."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Linear

from .masked_pooling import MaskedPooling


def masked_softmax(x: torch.Tensor, mask: torch.Tensor, **kwargs: int) -> torch.Tensor:
    if torch.sum(mask) == 0:
        return x
    masked = x.clone()
    masked[mask == 0] = -float("inf")
    return torch.softmax(masked, **kwargs)


class NodeEdgeBlock(nn.Module):
    def __init__(self, dx: int, de: int, dy: int, n_head: int, geom_dim: int, last_layer: bool = False) -> None:
        super().__init__()
        assert dx % n_head == 0, f"dx: {dx} -- nhead: {n_head}"
        self.dx, self.de, self.dy, self.df, self.n_head = dx, de, dy, int(dx / n_head), n_head
        self.in_E = Linear(de, de)  # noqa: N815
        self.x_e_mul1, self.x_e_mul2 = Linear(dx, de), Linear(dx, de)
        self.lin_dist1 = Linear(geom_dim, de)  # MiDi: Linear(2, de) on (distance, cosine)
        self.dist_add_e, self.dist_mul_e = Linear(de, de), Linear(de, de)
        self.k, self.q, self.v = Linear(dx, dx), Linear(dx, dx), Linear(dx, dx)
        self.a = Linear(dx, n_head, bias=False)
        self.out = Linear(dx * n_head, dx)
        self.e_att_mul = Linear(de, n_head)
        self.pos_att_mul = Linear(de, n_head)
        self.e_x_mul = MaskedPooling(de, dx, (2,))
        self.pos_x_mul = MaskedPooling(de, dx, (2,))
        self.y_e_mul, self.y_e_add = Linear(dy, de), Linear(dy, de)
        self.y_x_mul, self.y_x_add = Linear(dy, dx), Linear(dy, dx)
        self.last_layer = last_layer
        if not last_layer:
            self.y_y = Linear(dy, dy)
            self.x_y, self.e_y, self.dist_y = (
                MaskedPooling(dx, dy, (1,)),
                MaskedPooling(de, dy, (1, 2)),
                MaskedPooling(de, dy, (1, 2)),
            )
        self.e_pos1 = Linear(de, de, bias=False)
        self.e_pos2 = Linear(de, 1, bias=False)
        self.x_out, self.e_out = Linear(dx, dx), Linear(de, de)
        if not last_layer:
            self.y_out = nn.Sequential(nn.Linear(dy, dy), nn.ReLU(), nn.Linear(dy, dy))

    def forward(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        y: torch.Tensor,
        geom_feats: torch.Tensor,
        direction: torch.Tensor,
        node_mask: torch.Tensor,  # noqa: N803
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """-> (X [B, n, dx], E [B, n, n, de], y [B, dy], displacement [B, n, 3])."""
        n = X.shape[1]
        x_mask = node_mask.unsqueeze(-1)
        e_mask1, e_mask2 = x_mask.unsqueeze(2), x_mask.unsqueeze(1)
        dist1 = F.relu(self.lin_dist1(geom_feats)) * e_mask1 * e_mask2
        # 1. edges
        Y = self.in_E(E)  # noqa: N806
        x_e_mul1, x_e_mul2 = self.x_e_mul1(X) * x_mask, self.x_e_mul2(X) * x_mask
        Y = Y * x_e_mul1.unsqueeze(1) * x_e_mul2.unsqueeze(2) * e_mask1 * e_mask2  # noqa: N806
        dist_add, dist_mul = self.dist_add_e(dist1), self.dist_mul_e(dist1)
        Y = (Y + dist_add + Y * dist_mul) * e_mask1 * e_mask2  # noqa: N806
        y_e_add, y_e_mul = self.y_e_add(y).unsqueeze(1).unsqueeze(1), self.y_e_mul(y).unsqueeze(1).unsqueeze(1)
        E = (Y + y_e_add + Y * y_e_mul) * e_mask1 * e_mask2  # noqa: N806
        Eout = self.e_out(E) * e_mask1 * e_mask2  # noqa: N806
        # 2. nodes
        Q, K = (self.q(X) * x_mask).unsqueeze(2), (self.k(X) * x_mask).unsqueeze(1)  # noqa: N806
        a = self.a(Q * K / math.sqrt(Y.size(-1))) * e_mask1 * e_mask2  # [B, n, n, heads]
        a = a + self.e_att_mul(E) * a
        a = a + self.pos_att_mul(dist1) * a
        a = a * e_mask1 * e_mask2
        alpha = masked_softmax(a, e_mask2.expand(-1, n, -1, self.n_head), dim=2).unsqueeze(-1)
        V = (self.v(X) * x_mask).unsqueeze(1).unsqueeze(3)  # noqa: N806
        weighted_V = self.out((alpha * V).sum(dim=2).flatten(start_dim=2)) * x_mask  # noqa: N806
        weighted_V = weighted_V + self.e_x_mul(E, e_mask2) * weighted_V  # noqa: N806
        weighted_V = weighted_V + self.pos_x_mul(dist1, e_mask2) * weighted_V  # noqa: N806
        # y_x_add first: the order of the calls fixes the order of the gradient sums into the global stream
        y_x_add, y_x_mul = self.y_x_add(y).unsqueeze(1), self.y_x_mul(y).unsqueeze(1)
        newX = weighted_V * (y_x_mul + 1) + y_x_add  # noqa: N806
        Xout = self.x_out(newX) * x_mask  # noqa: N806
        # 3. global features
        y_out = None
        if not self.last_layer:
            y = self.y_y(y)
            new_y = y + self.x_y(newX, x_mask) + self.e_y(Y, e_mask1 * e_mask2) + self.dist_y(dist1, e_mask1 * e_mask2)
            y_out = self.y_out(new_y)
        # 4. positions: messages times the periodic displacement
        messages = self.e_pos2(F.relu(self.e_pos1(Y)))  # [B, n, n, 1]
        velocity = (messages * direction * e_mask1 * e_mask2).sum(dim=2) * x_mask
        return Xout, Eout, y_out, velocity
