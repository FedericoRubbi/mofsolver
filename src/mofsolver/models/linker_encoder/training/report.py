# report.py
"""The final checks of a pretraining of the linker encoder: retrieval between the branches (held-out, a training
subset, the conformer view), linear probes of h_2D and the invariance of f_3D."""

import numpy as np

from mofsolver.core.chemistry.conformers.conformer_table import ConformerTable
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry

from .trainer import EncoderTraining

HELD_OUT_EVALUATION, TRAIN_EVALUATION, PROBE_TRAIN = 2000, 2000, 6000


class EncoderReport:
    def __init__(self, registry: LinkerRegistry, conformers: ConformerTable, has_conformers: set[str]) -> None:
        self.registry, self.conformers, self.has_conformers = registry, conformers, has_conformers

    def span(self, identity: str) -> float:
        """Largest distance between two heavy atoms of the first conformer."""
        if identity not in self.has_conformers:
            return np.nan
        first = self.conformers.coordinates(identity)[0]
        return float(np.max(np.linalg.norm(first[:, None] - first[None], axis=-1)))

    def report(
        self,
        training: EncoderTraining,
        final_step: int,
        train_ids: list[str],
        held_ids: list[str],
        held_evaluation: list[str],
    ) -> dict:
        evaluation = training.evaluation
        targets = {
            "n_cand": lambda i: len(self.registry.types[i]["cand"]),
            "n_heavy": lambda i: self.registry.types[i]["n_heavy"],
            "span": self.span,
        }
        probes = evaluation.probes(train_ids[:PROBE_TRAIN], held_ids[:HELD_OUT_EVALUATION], targets)
        invariance = evaluation.invariance(held_evaluation or train_ids)
        conformer_view = [i for i in held_ids if i in self.has_conformers][:HELD_OUT_EVALUATION]
        return dict(
            final_step=final_step,
            retrieval_held=evaluation.retrieval(held_evaluation),
            retrieval_train_subset=evaluation.retrieval(train_ids[:TRAIN_EVALUATION]),
            retrieval_held_conformer_view=evaluation.retrieval(conformer_view, mode="conformer"),
            probes=probes,
            f3d_invariance_rel=invariance,
            n_params=sum(p.numel() for p in training.parameters),
        )
