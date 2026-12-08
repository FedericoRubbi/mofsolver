# evaluation.py
"""Checks of a trained Contrastive Linker Encoder: retrieval between the branches, linear probes of h_2D, invariance of
f_3D."""

from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from mofsolver.models.linker_encoder.contrastive_heads import ContrastiveHeads
from mofsolver.models.linker_encoder.geometry_encoder import GeometryEncoder
from mofsolver.models.linker_encoder.graph_encoder import GraphEncoder

from .linker_dataset import LinkerDataset

MIN_PROBE_TRAIN, MIN_PROBE_TEST = 50, 20
INVARIANCE_TYPES = 16


class EncoderEvaluation:
    def __init__(
        self,
        dataset: LinkerDataset,
        graph_encoder: GraphEncoder,
        geometry_encoder: GeometryEncoder,
        heads: ContrastiveHeads,
        rng: np.random.Generator,
        pair_budget: int,
        device: torch.device,
    ) -> None:
        self.dataset = dataset
        self.graph_encoder, self.geometry_encoder, self.heads = graph_encoder, geometry_encoder, heads
        self.rng = rng
        self.pair_budget = pair_budget
        self.device = device

    @torch.no_grad()
    def retrieval(self, ids: Sequence[str], mode: str = "crystal") -> dict:
        """Top-1 and top-10 accuracy of finding the geometry embedding of a type from its graph embedding (and top-1
        back)."""
        graph, geometry = [], []
        for chunk in self.dataset.sorted_chunks(ids, 128, 4, self.pair_budget):
            batch = self.dataset.batch(chunk, self.rng, mode=mode, device=self.device)
            _, graph_embedding = self.graph_encoder(batch.categorical, batch.adjacency, batch.mask, batch.descriptors)
            _, geometry_embedding = self.geometry_encoder(
                batch.atomic_numbers, batch.positions, batch.mask, batch.candidates
            )
            graph.append(F.normalize(self.heads.graph_projection(graph_embedding), dim=-1))
            geometry.append(F.normalize(self.heads.geometry_projection(geometry_embedding), dim=-1))
        similarity = torch.cat(graph) @ torch.cat(geometry).t()  # [T, T]
        target = torch.arange(len(ids), device=self.device)
        return dict(
            n=len(ids),
            r1_2d_to_3d=float((similarity.argmax(1) == target).float().mean()),
            r1_3d_to_2d=float((similarity.argmax(0) == target).float().mean()),
            r10_2d_to_3d=float((similarity.topk(10, 1).indices == target[:, None]).any(1).float().mean()),
        )

    @torch.no_grad()
    def graph_embeddings(self, ids: Sequence[str]) -> tuple[list[str], np.ndarray]:
        """(ids sorted by size, h_2D [T, 256])."""
        order, embeddings = [], []
        for chunk in self.dataset.sorted_chunks(ids, 256, 4, self.pair_budget):
            batch = self.dataset.batch(chunk, self.rng, mode="conformer", device=self.device)
            embeddings.append(self.graph_encoder(batch.categorical, batch.adjacency, batch.mask, batch.descriptors)[1])
            order += chunk
        return order, torch.cat(embeddings).cpu().numpy()

    def probes(
        self, train_ids: Sequence[str], test_ids: Sequence[str], targets: dict[str, Callable[[str], float]]
    ) -> dict:
        """Ridge regression from h_2D (train types) to each target (test types): R^2 and exact match after rounding."""
        train_order, train_embeddings = self.graph_embeddings(train_ids)
        test_order, test_embeddings = self.graph_embeddings(test_ids)
        out = {}
        for name, target in targets.items():
            train_values = np.asarray([target(i) for i in train_order], np.float64)
            test_values = np.asarray([target(i) for i in test_order], np.float64)
            train_ok, test_ok = ~np.isnan(train_values), ~np.isnan(test_values)
            if train_ok.sum() < MIN_PROBE_TRAIN or test_ok.sum() < MIN_PROBE_TEST:
                continue
            predicted = self.ridge(train_embeddings[train_ok], train_values[train_ok], test_embeddings[test_ok])
            truth = test_values[test_ok]
            r2 = 1 - ((predicted - truth) ** 2).sum() / ((truth - truth.mean()) ** 2).sum()
            out[name] = dict(
                r2=float(r2), exact_after_rounding=float((np.round(predicted) == truth).mean()), n=int(test_ok.sum())
            )
        return out

    @staticmethod
    def ridge(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, penalty: float = 1.0) -> np.ndarray:
        """w = (X^T X + lambda I)^-1 X^T (y - mean y) on standardised features."""
        mean, scale = train_x.mean(0), train_x.std(0) + 1e-6
        train_x, test_x = (train_x - mean) / scale, (test_x - mean) / scale
        weights = np.linalg.solve(
            train_x.T @ train_x + penalty * np.eye(train_x.shape[1]), train_x.T @ (train_y - train_y.mean())
        )
        return test_x @ weights + train_y.mean()

    @torch.no_grad()
    def invariance(self, ids: Sequence[str]) -> float:
        """max |f_3D(x) - f_3D(Q x + 3)| / max |f_3D(x)| for a random orthogonal Q."""
        batch = self.dataset.batch(ids[:INVARIANCE_TYPES], self.rng, mode="crystal", device=self.device)
        _, reference = self.geometry_encoder(batch.atomic_numbers, batch.positions, batch.mask, batch.candidates)
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, device=self.device))
        moved = (batch.positions @ rotation.t() + 3.0) * batch.mask.unsqueeze(-1)  # [B, N, 3]
        _, transformed = self.geometry_encoder(batch.atomic_numbers, moved, batch.mask, batch.candidates)
        return float((reference - transformed).abs().max() / reference.abs().max())
