# midi_step.py
"""One training step of Topology MiDi: the connectivity corrupted at time t, the points at time t' (t' = t for the
shared fraction of the batch), and the joint loss of the denoiser's predictions."""

import torch

from ..connectivity_diffusion import corrupt
from ..topology_midi import TopologyMiDi
from .midi_loss import midi_loss


class MidiStep:
    def __init__(
        self, model: TopologyMiDi, schedule: torch.nn.Module, data: object, steps: int, shared_fraction: float,
        auxiliary_weight: float, coordinate_weight: float, device: torch.device,
    ) -> None:  # fmt: skip
        """data: the TrainingData (linker embeddings and automorphisms)."""
        self.model, self.schedule, self.data, self.steps = model, schedule, data, steps
        self.shared_fraction, self.auxiliary_weight, self.coordinate_weight = (
            shared_fraction,
            auxiliary_weight,
            coordinate_weight,
        )
        self.device = device

    def __call__(self, batch: object) -> tuple:
        size, steps, device = len(batch.rows), self.steps, self.device
        time = torch.randint(1, steps + 1, (size,), device=device)
        shared = torch.arange(size, device=device) < int(round(size * self.shared_fraction))
        coordinate_time = torch.where(shared, time, torch.randint(1, steps + 1, (size,), device=device))
        state, channels = corrupt(batch, time, steps)
        points, _ = self.schedule.corrupt(batch.points, coordinate_time)
        points = points * batch.point_mask.unsqueeze(-1)
        linker = self.data.embeddings.gather(batch.type_rows, batch.channel_counts, batch.channels.shape[-1])
        logits = self.model(state, channels, batch, time, coordinate_time, linker, points)
        inputs = (batch, state, channels, points, coordinate_time, self.schedule, self.model, self.data.automorphisms)
        return midi_loss(*logits, *inputs, self.auxiliary_weight, self.coordinate_weight)
