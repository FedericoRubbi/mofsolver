# reference_context.py
"""Everything about a target's deposited structure that the criteria compare a candidate with, computed once per
process."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from pymatgen.core import Structure

from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset
from mofsolver.evaluation.benchmark.candidate_structure import CandidateStructure
from mofsolver.evaluation.benchmark.reference_structure import ReferenceStructure
from mofsolver.evaluation.metrics.connectivity.coarse_bond_graph import CoarseBondGraph
from mofsolver.evaluation.metrics.lattice.lattice_criteria import LatticeCriteria
from mofsolver.evaluation.metrics.structure.validity import Validity


@dataclass
class ReferenceContext:
    reference: ReferenceStructure
    primitive: np.ndarray  # [3, 3] primitive lattice
    multiplicity: int  # atoms in the cell / atoms in the primitive cell
    validity: dict  # Validity.score of the deposited structure
    coarse_graph: CoarseBondGraph | str  # or the reason why it has none
    structure: Structure
    formula: str

    _cache: ClassVar[dict] = {}

    @classmethod
    def of(cls, dataset: str, split: str, target: int) -> "ReferenceContext":
        key = (dataset, split, target)
        if key not in cls._cache:
            reference = BenchmarkDataset(dataset).reference(split, target)
            z, lattice, fractional = reference.atomic_numbers, reference.lattice, reference.fractional
            primitive, multiplicity = LatticeCriteria.primitive(z, lattice, fractional)
            try:
                coarse_graph = CoarseBondGraph(z, lattice, fractional)
            except ValueError as error:
                coarse_graph = str(error)
            cls._cache[key] = cls(
                reference,
                primitive,
                multiplicity,
                Validity().score(z, lattice, fractional),
                coarse_graph,
                CandidateStructure(z, lattice, fractional).pymatgen(),
                CandidateStructure.reduced_formula(z),
            )
        return cls._cache[key]
