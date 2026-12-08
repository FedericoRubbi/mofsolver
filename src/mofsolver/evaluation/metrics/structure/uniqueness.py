# uniqueness.py
"""Uniqueness (thesis, Section 'Uniqueness and Novelty'): the candidates of one target grouped by StructureMatcher at
its default tolerances (ltol 0.2, stol 0.3, angle_tol 5 deg, primitive cells and supercells allowed)."""

from collections.abc import Sequence

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from mofsolver.evaluation.benchmark.candidate_structure import CandidateStructure

from .structure_match import StructureMatch


class UniquenessGroups:
    @staticmethod
    def groups(structures: Sequence[Structure]) -> list[int]:
        """Greedy grouping: every structure joins the first group whose first member it matches, else opens a new
        group."""
        matcher, representatives, labels = StructureMatcher(), [], []
        for structure in structures:
            group = next((g for g, r in enumerate(representatives) if StructureMatch.same(structure, r, matcher)), None)
            if group is None:
                group = len(representatives)
                representatives.append(structure)
            labels.append(group)
        return labels

    @classmethod
    def of_target(cls, target: int, slots: Sequence[dict]) -> dict:
        """{target, groups: slot k -> group, distinct} over the slots with a finite cell of plausible volume."""
        kept = [(c["k"], CandidateStructure(c["z"], c["lat"], c["frac"])) for c in slots if c["z"] is not None]
        kept = [(k, s.pymatgen()) for k, s in kept if s.has_plausible_volume()]
        labels = cls.groups([s for _, s in kept]) if kept else []
        return dict(
            target=target,
            groups={int(k): int(g) for (k, _), g in zip(kept, labels, strict=True)},
            distinct=len(set(labels)),
        )
