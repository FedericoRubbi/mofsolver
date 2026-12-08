# graph_features.py
"""Node features X [B, n, dx], edge features E [B, n, n, de], global features y [B, dy] and positions [B, n, 3] of a
batch of graphs (MiDi's PlaceHolder)."""

from dataclasses import dataclass

import torch


@dataclass
class GraphFeatures:
    X: torch.Tensor  # noqa: N815
    E: torch.Tensor  # noqa: N815
    y: torch.Tensor | None
    pos: torch.Tensor | None
    node_mask: torch.Tensor  # [B, n]
    X_hid: torch.Tensor | None = None  # noqa: N815  the final hidden states, read by the channel head
    E_hid: torch.Tensor | None = None  # noqa: N815

    def mask(self) -> "GraphFeatures":
        """Zero the features of the padding nodes and of the pairs that contain one."""
        x_mask = self.node_mask.unsqueeze(-1)
        self.X = self.X * x_mask
        self.E = self.E * x_mask.unsqueeze(2) * x_mask.unsqueeze(1)
        if self.pos is not None:
            self.pos = self.pos * x_mask
        return self
