# linker_dataset.py
"""Linker types with their features, in-crystal occurrences and conformers, as batches for the encoder."""

import hashlib
from collections.abc import Iterator, Sequence

import numpy as np
import torch

from mofsolver.core.chemistry.conformers.conformer_table import ConformerTable
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.models.linker_encoder.contrastive_heads import DISTANCE_TARGET_DIM
from mofsolver.models.linker_encoder.linker_batch import LinkerBatch
from mofsolver.models.linker_encoder.linker_features import DESCRIPTOR_DIM, LinkerFeatures

VIEW_MODES = ("crystal", "conformer", "mixed")


class LinkerDataset:
    """Types with 1..max_heavy heavy atoms. A 3D view of a type is one in-crystal occurrence or one conformer (heavy
    atoms in canonical order); 'mixed' draws the source uniformly among those available."""

    def __init__(
        self,
        registry: LinkerRegistry,
        occurrences: dict[str, list[np.ndarray]] | None = None,
        conformers: ConformerTable | None = None,
        max_heavy: int = 96,
    ) -> None:
        self.registry = registry
        self.occurrences = occurrences or {}
        self.conformers = conformers or ConformerTable()
        self.ids = [identity for identity, t in registry.types.items() if 1 <= t["n_heavy"] <= max_heavy]
        self.n_heavy = {identity: registry.types[identity]["n_heavy"] for identity in self.ids}
        self._features: dict[str, LinkerFeatures] = {}
        self._distance_targets: dict[str, np.ndarray | None] = {}

    def features(self, identity: str) -> LinkerFeatures:
        if identity not in self._features:
            self._features[identity] = LinkerFeatures.of_type(self.registry.types[identity])
        return self._features[identity]

    def distance_target(self, identity: str) -> np.ndarray | None:
        """Mean and standard deviation over the conformers of [candidate distance min, median, max ; largest distance] /
        10, or None with fewer than two candidates or no conformer."""
        if identity not in self._distance_targets:
            coordinates = self.conformers.coordinates(identity)
            rows = self.features(identity).candidate_rows
            target = None
            if coordinates is not None and len(rows) >= 2:
                values = []
                for conformer in coordinates:
                    distances = np.linalg.norm(conformer[:, None] - conformer[None], axis=-1)  # [n, n]
                    candidate = distances[np.ix_(rows, rows)][np.triu_indices(len(rows), 1)]
                    values.append([candidate.min(), np.median(candidate), candidate.max(), distances.max()])
                values = np.asarray(values, np.float32)  # [C, 4]
                target = np.concatenate([values.mean(0), values.std(0)]) / 10.0  # [8]
            self._distance_targets[identity] = target
        return self._distance_targets[identity]

    def view(self, identity: str, rng: np.random.Generator, mode: str = "mixed") -> np.ndarray | None:
        """Heavy-atom coordinates [n_heavy, 3] of one 3D view, or None."""
        assert mode in VIEW_MODES
        occurrences = self.occurrences.get(identity)
        conformers = self.conformers.coordinates(identity)
        if mode == "mixed":
            available = [
                name
                for name, present in (("crystal", occurrences is not None), ("conformer", conformers is not None))
                if present
            ]
            if not available:
                return None
            mode = available[rng.integers(len(available))]
        if mode == "crystal" and occurrences is not None:
            return np.asarray(occurrences[rng.integers(len(occurrences))], np.float32)
        if mode == "conformer" and conformers is not None:
            return np.asarray(conformers[rng.integers(len(conformers))], np.float32)
        return None

    def batch(
        self, ids: Sequence[str], rng: np.random.Generator, mode: str = "mixed", device: str = "cpu"
    ) -> LinkerBatch:
        features = [self.features(identity) for identity in ids]
        b, n = len(ids), max(len(f.atomic_numbers) for f in features)
        batch = LinkerBatch(
            categorical=torch.zeros((b, n, 5), dtype=torch.long),
            adjacency=torch.zeros((b, n, n)),
            mask=torch.zeros((b, n), dtype=torch.bool),
            descriptors=torch.zeros((b, DESCRIPTOR_DIM)),
            atomic_numbers=torch.zeros((b, n), dtype=torch.long),
            positions=torch.zeros((b, n, 3)),
            candidates=torch.zeros((b, n), dtype=torch.bool),
            orbits=torch.full((b, n), -1, dtype=torch.long),
            distance_targets=torch.zeros((b, DISTANCE_TARGET_DIM)),
            has_distance_target=torch.zeros(b, dtype=torch.bool),
            has_view=torch.zeros(b, dtype=torch.bool),
        )
        for k, (identity, f) in enumerate(zip(ids, features, strict=True)):
            m = len(f.atomic_numbers)
            batch.categorical[k, :m] = torch.from_numpy(f.categorical)
            batch.adjacency[k, :m, :m] = torch.from_numpy(f.adjacency)
            batch.mask[k, :m] = True
            batch.descriptors[k] = torch.from_numpy(f.descriptors)
            batch.atomic_numbers[k, :m] = torch.from_numpy(f.atomic_numbers)
            batch.candidates[k, f.candidate_rows] = True
            batch.orbits[k, :m] = torch.from_numpy(f.orbits)
            view = self.view(identity, rng, mode)
            if view is not None:
                batch.positions[k, :m] = torch.from_numpy(view - view.mean(0, keepdims=True))
                batch.has_view[k] = True
            target = self.distance_target(identity)
            if target is not None:
                batch.distance_targets[k] = torch.from_numpy(target)
                batch.has_distance_target[k] = True
        return batch.to(device)

    def sorted_chunks(
        self, ids: Sequence[str], max_batch: int, min_batch: int, pair_budget: int
    ) -> Iterator[list[str]]:
        """Consecutive chunks of the ids sorted by size, each with batch * N^2 <= pair_budget, N the largest type of the
        next max_batch ids, within [min_batch, max_batch]."""
        order = sorted(ids, key=lambda identity: self.n_heavy[identity])
        start = 0
        while start < len(order):
            largest = self.n_heavy[order[min(len(order) - 1, start + max_batch - 1)]]
            size = max(min_batch, min(max_batch, pair_budget // (largest * largest)))
            yield order[start : start + size]
            start += size

    @staticmethod
    def held_out_split(ids: Sequence[str], fraction: float = 0.1) -> tuple[list[str], list[str]]:
        """(train, held out), deterministic by the hash of the identity."""
        train, held = [], []
        for identity in ids:
            (
                held if int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction else train
            ).append(identity)
        return train, held
