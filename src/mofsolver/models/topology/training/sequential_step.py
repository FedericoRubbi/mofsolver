# sequential_step.py
"""One training step of the sequential model (the ablation): the connectivity corrupted at time t and its loss over the
legal relabellings; and the cost of a row in the pair budget of the batches."""

import torch

from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL

from ..connectivity_diffusion import corrupt
from ..sequential_model import SequentialModel
from .connectivity_loss import connectivity_loss


class SequentialStep:
    def __init__(
        self, model: SequentialModel, data: object, steps: int, auxiliary_weight: float, device: torch.device
    ) -> None:
        """data: the TrainingData (linker embeddings and automorphisms)."""
        self.model, self.data, self.steps, self.auxiliary_weight, self.device = (
            model,
            data,
            steps,
            auxiliary_weight,
            device,
        )

    @staticmethod
    def cost(row: dict, donors: bool, count_channels: bool) -> int:
        """N^2, plus the channel entries when they count in the budget."""
        blocks, metals = int((row["role"] == ROLE_BLOCK).sum()), int((row["role"] == ROLE_METAL).sum())
        channels = metals * blocks * int(row["block_K"].max()) if donors and blocks and count_channels else 0
        return len(row["z"]) ** 2 + channels

    def __call__(self, batch: object) -> tuple:
        time = torch.randint(1, self.steps + 1, (len(batch.rows),), device=self.device)
        state, channels = corrupt(batch, time, self.steps)
        linker = self.data.embeddings.gather(batch.type_rows, batch.channel_counts, batch.channels.shape[-1])
        logits = self.model(state, channels, batch, time, linker)
        return connectivity_loss(
            *logits, batch, state, channels, self.model, self.data.automorphisms, self.auxiliary_weight
        )
