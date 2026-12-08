# panel_connectivity.py
"""Joint (Topology MiDi) or sequential sampling of the connectivity of the rows of a panel, one batch at a time: block
adjacency, channels and, in joint mode, the points of every row, with the exact matches against the reference."""

import numpy as np
import torch

from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL
from mofsolver.evaluation.metrics.connectivity.atomic_match import exact_match_atomic
from mofsolver.evaluation.metrics.connectivity.block_match import exact_match
from mofsolver.models.linker_encoder.linker_embeddings import LinkerEmbeddings

from ..data.coarse_batch import CoarseBatch
from ..data.joint_batch import joint_batch
from .midi_sampling import sample_midi
from .sequential_sampling import sample_connectivity

MODELS = ("sequential", "joint")
ATOMIC_MATCH_LIMIT = 60


class PanelConnectivity:
    def __init__(
        self, kind: str, model: torch.nn.Module, checkpoint: dict, schedule: object, embeddings: LinkerEmbeddings,
        relations: object, device: torch.device,
    ) -> None:  # fmt: skip
        assert kind in MODELS, kind
        self.kind, self.model, self.schedule, self.embeddings = kind, model, schedule, embeddings
        self.relations, self.device = relations, device
        self.steps = checkpoint["args"]["T"]
        self.log_prior = (float(np.log(checkpoint["w_ord"])), float(np.log(checkpoint["w_chan"])))

    @staticmethod
    def uses_wildcard(row: dict, channels: np.ndarray) -> bool:
        metals, blocks = np.where(row["role"] == ROLE_METAL)[0], np.where(row["role"] == ROLE_BLOCK)[0]
        return any(channels[m, b, int(row["block_K"][b]) - 1] == 1 for m in metals for b in blocks)

    def sample(self, chunk: list[dict], generator: torch.Generator) -> tuple[dict[str, np.ndarray], list[dict]]:
        """({'<id>|A', '<id>|C' (and '<id>|X' in joint mode): arrays}, one answer per row)."""
        if self.kind == "joint":
            batch = joint_batch(chunk, self.embeddings.row_of, self.relations)
        else:
            batch = CoarseBatch.of(chunk, self.embeddings.row_of, True, self.relations)
        batch = batch.to(self.device)
        linker = self.embeddings.gather(batch.type_rows, batch.channel_counts, batch.channels.shape[-1])
        if self.kind == "sequential":
            (state, channels), points = (
                sample_connectivity(self.model, batch, linker, self.steps, generator, self.log_prior),
                None,
            )
        else:
            state, channels, points = sample_midi(
                self.model, batch, linker, self.schedule, self.steps, mode="joint", generator=generator,
                log_prior=self.log_prior,
            )  # fmt: skip
        padded, out, answers = batch.atomic_numbers.shape[1], {}, []
        for j, row in enumerate(chunk):
            identity, n = row["sample_id"], len(row["z"])
            adjacency = state[j, :n, :n].cpu().numpy().astype(np.int8)
            channel = channels[j, :n, :n].cpu().numpy().astype(np.int8)
            out[f"{identity}|A"], out[f"{identity}|C"] = adjacency, channel
            if points is not None:
                donors = len(row["sub_block"])
                joined = torch.cat([points[j, :n], points[j, padded : padded + donors]])
                out[f"{identity}|X"] = joined.cpu().numpy().astype(np.float32)
            answers.append({
                "sample_id": identity,
                "n": n,
                "exact_block": bool(exact_match(row, adjacency)),
                "exact_atomic": exact_match_atomic(row, adjacency, channel, ATOMIC_MATCH_LIMIT),
                "wildcard": bool(self.uses_wildcard(row, channel)),
            })  # fmt: skip
        return out, answers
