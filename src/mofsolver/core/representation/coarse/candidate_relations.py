# candidate_relations.py
"""Relation classes [K, K] between the candidate donors of every linker type (DonorCandidates.relations), memoised."""

from typing import ClassVar

import numpy as np

from mofsolver.core.chemistry.linkers.donor_candidates import DonorCandidates
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry


class CandidateRelations:
    computed: ClassVar[dict[str, np.ndarray]] = {}  # shared by all registries of a process, as type ids are global

    def __init__(self, registry: LinkerRegistry) -> None:
        self.registry = registry

    def __call__(self, type_id: str) -> np.ndarray:
        if type_id not in self.computed:
            self.computed[type_id] = DonorCandidates.relations(self.registry.types[type_id])
        return self.computed[type_id]
