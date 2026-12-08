# candidate_score.py
"""Per-candidate criteria (thesis, Chapter 'Problem Formulation and Evaluation', Appendix 'The Evaluator'): lattice,
agreement with the pattern (Rwp), validity, intact linkers, connectivity match, structure match (site tolerances 0.5 and
0.9, same composition only) and novelty. Stability is computed by `run_energy`, uniqueness per target by
`run_unique`."""

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from mofsolver.evaluation.benchmark.candidate_structure import CandidateStructure
from mofsolver.evaluation.metrics.connectivity.coarse_bond_graph import CoarseBondGraph
from mofsolver.evaluation.metrics.connectivity.connectivity_match import ConnectivityMatch
from mofsolver.evaluation.metrics.lattice.lattice_criteria import LatticeCriteria
from mofsolver.evaluation.metrics.structure.novelty_index import NoveltyIndex
from mofsolver.evaluation.metrics.structure.pattern_agreement import pattern_agreement
from mofsolver.evaluation.metrics.structure.structure_match import StructureMatch
from mofsolver.evaluation.metrics.structure.validity import Validity
from mofsolver.utils.parallel.time_limit import TimeLimit
from mofsolver.utils.parallel.time_limit_error import TimeLimitError

from .reference_context import ReferenceContext

SECONDS_PER_CANDIDATE = 600
FAIL = dict(
    present=False,
    same_composition=False,
    lat_ok=False,
    match_5=False,
    match_10=False,
    vol_err=None,
    edge_err=None,
    angle_err=None,
    rwp=1.0,
    cos=0.0,
    valid=False,
    valid_lenient=False,
    ligands_intact=False,
    topo_exact=False,
    topo_net=False,
    topo_inventory=False,
    rms05=None,
    rms09=None,
    novel=False,
)
ERROR_LENGTH, TOPOLOGY_ERROR_LENGTH = 100, 80


class CandidateScore:
    @classmethod
    def within_limit(cls, job: tuple[dict, str]) -> dict:
        """The score of (slot, split), or a failed score with the error (a timeout after SECONDS_PER_CANDIDATE)."""
        slot, split = job
        try:
            with TimeLimit(SECONDS_PER_CANDIDATE):
                return cls.score(slot, split)
        except TimeLimitError:
            return dict(target=slot["target"], k=slot["k"], **FAIL, error="timeout")
        except Exception as error:  # noqa: BLE001
            message = f"{type(error).__name__}: {str(error)[:100]}"
            return dict(target=slot["target"], k=slot["k"], **FAIL, error=message)

    @classmethod
    def score(cls, slot: dict, split: str) -> dict:
        """Every per-candidate criterion of one slot; FAIL for a missing slot or a degenerate cell."""
        out = dict(target=slot["target"], k=slot["k"], **FAIL)
        if slot.get("z") is None:
            return out
        context = ReferenceContext.of(slot["dataset"], split, slot["target"])
        z, lattice, fractional = slot["z"], slot["lat"], slot["frac"]
        candidate = CandidateStructure(z, lattice, fractional)
        out["present"] = True
        out["same_composition"] = bool(sorted(z.tolist()) == sorted(context.reference.atomic_numbers.tolist()))
        if not candidate.has_plausible_cell():
            out["error"] = "degenerate_cell"
            return out
        out.update(LatticeCriteria.metrics(lattice, context.reference.lattice, context.primitive, context.multiplicity))
        try:
            out["cos"], out["rwp"] = pattern_agreement(z, lattice, fractional, context.reference.intensity)
        except Exception as error:  # noqa: BLE001
            out["error_pxrd"] = str(error)[:ERROR_LENGTH]
        cls._validity(out, z, lattice, fractional, context)
        cls._connectivity(out, candidate, context)
        structure = candidate.pymatgen()
        if out["same_composition"]:
            out["rms05"] = StructureMatch.rms(structure, context.structure, 0.5)
            out["rms09"] = StructureMatch.rms(structure, context.structure, 0.9)
        # novelty against the training structures of the candidate's own reduced formula (a candidate whose composition
        # differs from the reference, as Xrd2MOF assembles building blocks, is compared with its own formula)
        formula = context.formula if out["same_composition"] else CandidateStructure.reduced_formula(z)
        out["novel"] = cls._novel(structure, NoveltyIndex.of(slot["dataset"]).get(formula, []))
        return out

    @staticmethod
    def _novel(structure: Structure, training: list) -> bool:
        """No training structure of the formula matches at the default tolerances (a failure inside pymatgen is no
        match)."""
        matcher = StructureMatcher()
        for _, z, lattice, fractional in training:
            try:
                if matcher.fit(structure, CandidateStructure(z, lattice, fractional).pymatgen()):
                    return False
            except Exception:  # noqa: BLE001
                pass
        return True

    @staticmethod
    def _validity(
        out: dict, z: np.ndarray, lattice: np.ndarray, fractional: np.ndarray, context: ReferenceContext
    ) -> None:
        try:
            verdict = Validity.verdict(Validity().score(z, lattice, fractional), context.validity)
            out.update(
                {
                    key: verdict[key]
                    for key in ("valid", "valid_lenient", "ligands_intact", "a_bonds", "b_clash", "c_fragments")
                }
            )
        except Exception as error:  # noqa: BLE001
            out["error_validity"] = str(error)[:ERROR_LENGTH]

    @staticmethod
    def _connectivity(out: dict, candidate: CandidateStructure, context: ReferenceContext) -> None:
        if isinstance(context.coarse_graph, str):
            out["error_topology"] = "truth_" + context.coarse_graph
            return
        try:
            match = ConnectivityMatch.match_all(
                context.coarse_graph, CoarseBondGraph(candidate.atomic_numbers, *candidate.right_handed())
            )
            out.update(
                topo_exact=bool(match["exact"]), topo_net=bool(match["net"]), topo_inventory=bool(match["inventory"])
            )
        except Exception as error:  # noqa: BLE001  (a structure without a coarse graph does not match)
            out["error_topology"] = str(error)[:TOPOLOGY_ERROR_LENGTH]
