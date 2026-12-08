# panel_placements.py
"""Placement mode of Topology MiDi over the rows of a panel: the connectivity is clamped (reference, or generated) and
only the coordinates are denoised, `starts` placements per instance in forwards of copies * N^2 <= `pair_budget`."""

import numpy as np
import torch

from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL
from mofsolver.models.linker_encoder.linker_embeddings import LinkerEmbeddings

from ..data.joint_batch import joint_batch
from .midi_sampling import sample_midi


class PanelPlacements:
    def __init__(
        self, model: torch.nn.Module, checkpoint: dict, schedule: object, embeddings: LinkerEmbeddings,
        relations: object, sampler: dict, starts: int, pair_budget: int, device: torch.device,
    ) -> None:  # fmt: skip
        self.model, self.schedule, self.embeddings, self.relations = model, schedule, embeddings, relations
        self.sampler, self.starts, self.pair_budget, self.device = sampler, starts, pair_budget, device
        self.steps = checkpoint["args"]["T"]

    @staticmethod
    def with_connectivity(row: dict, generated: object | None) -> dict | None:
        """The row with the generated adjacency and channels (None when the graph is missing)."""
        if generated is None:
            return row
        identity = row["sample_id"]
        if f"{identity}|A" not in generated.files:
            return None
        channels = generated[f"{identity}|C"]
        metals, blocks = np.where(row["role"] == ROLE_METAL)[0], np.where(row["role"] == ROLE_BLOCK)[0]
        row["adjacency"] = generated[f"{identity}|A"].astype(np.int64)
        row["chan_pos"] = [
            (int(m), int(b), int(k))
            for m in metals
            for b in blocks
            for k in range(int(row["block_K"][b]))
            if channels[m, b, k] == 1
        ]
        return row

    def place(self, row: dict, generator: torch.Generator) -> np.ndarray:
        """[starts, n + donors, 3] placements of one row: its coarse nodes, then its donor points."""
        size = len(row["pts"])
        per, placements = max(1, min(self.starts, self.pair_budget // (size * size))), []
        for first in range(0, self.starts, per):
            copies = [row] * min(per, self.starts - first)
            batch = joint_batch(copies, self.embeddings.row_of, self.relations).to(self.device)
            linker = self.embeddings.gather(batch.type_rows, batch.channel_counts, batch.channels.shape[-1])
            _, _, points = sample_midi(
                self.model, batch, linker, self.schedule, self.steps, mode="place", generator=generator, **self.sampler
            )
            n, padded, donors = len(row["z"]), batch.atomic_numbers.shape[1], len(row["sub_block"])
            joined = torch.cat([points[:, :n], points[:, padded : padded + donors]], 1)
            placements.append(joined.cpu().numpy().astype(np.float32))
        return np.concatenate(placements)
