# candidate_scoring.py
"""A candidate (a labelled peak list, a list written by the Reflection Transformer, or a cell) refined against the
observed peaks and scored against the true lattice (thesis, Section 'Refinement and Selection')."""

from collections.abc import Sequence

import numpy as np

from mofsolver.core.crystal.cell_metric import cell_from_metric, metric_to_vector, reciprocal_metric
from mofsolver.core.diffraction.bragg_geometry import q_from_two_theta, quadratic_form, two_theta_from_q
from mofsolver.core.lattice.indexing.candidate_refinement import CandidateRefinement
from mofsolver.core.lattice.indexing.figure_of_merit import WINDOW, figure_of_merit
from mofsolver.core.lattice.indexing.hard_refinement import LINES_BEYOND_LAST_PEAK, MAX_TWO_THETA
from mofsolver.core.lattice.indexing.list_cell_fit import ListCellFit
from mofsolver.core.lattice.indexing.refined_cell import RefinedCell
from mofsolver.core.lattice.line_list import allowed_lines

from .list_criteria import ListCriteria
from .truth import Truth
from .truth_table import TruthTable

Candidate = tuple  # ('labels', hkl, selected) | ('list', hkl, 2theta, I) | ('cell', G*)


class CandidateScoring:
    @staticmethod
    def labels_figure_of_merit(two_theta: np.ndarray, hkl: np.ndarray, reciprocal_metric: np.ndarray) -> float:
        """M of a labelled list under the cell fitted to it (the ranking key of the unrefined candidates)."""
        q_observed, q_assigned = q_from_two_theta(two_theta), quadratic_form(hkl, reciprocal_metric)
        indexed = np.abs(two_theta_from_q(q_assigned) - two_theta) <= WINDOW
        lines, q_lines = allowed_lines(
            reciprocal_metric, q_from_two_theta(min(two_theta.max() + LINES_BEYOND_LAST_PEAK, MAX_TWO_THETA))
        )
        return 0.0 if lines is None else figure_of_merit(q_observed, q_assigned, indexed, q_lines)

    @staticmethod
    def _empty(n_observed: int, truth: Truth) -> dict:
        score = ListCriteria.score(
            np.zeros((0, 3), np.int64),
            np.zeros(0),
            np.zeros(0),
            truth.hkl,
            truth.two_theta,
            truth.cell,
            truth.primitives,
        )
        return dict(score, n_pred=n_observed, fom=0.0)

    @classmethod
    def score(
        cls,
        two_theta: np.ndarray,
        intensity: np.ndarray,
        candidate: Candidate,
        truth: Truth,
        unrefined: bool = True,
        refined: bool = True,
    ) -> dict:
        """{'raw': score or None, 'ref': score or None}; the precision is charged over all n input peaks."""
        out, seed = {"raw": None, "ref": None}, None
        if candidate[0] in ("labels", "list"):
            if candidate[0] == "labels":
                _, labels, selected = candidate
                hkl, peaks, weights, n_input = (
                    labels[selected],
                    two_theta[selected],
                    intensity[selected],
                    len(two_theta),
                )
            else:
                _, hkl, peaks, weights = candidate
                two_theta, intensity, n_input = peaks, weights, len(peaks)  # a list carries its own peaks
            cell = ListCellFit.intensity_weighted_fit(hkl, peaks, weights)[0] if len(peaks) >= 2 else None
            if cell is not None:
                seed = reciprocal_metric(cell)
            if unrefined:
                if cell is None:
                    out["raw"] = cls._empty(n_input, truth)
                else:
                    score = ListCriteria.score(
                        hkl, peaks, weights, truth.hkl, truth.two_theta, truth.cell, truth.primitives, cell=cell
                    )
                    out["raw"] = dict(score, n_pred=n_input, fom=cls.labels_figure_of_merit(peaks, hkl, seed))
        else:
            seed = candidate[1]
        if refined:
            out["ref"] = cls._refined_score(two_theta, intensity, seed, truth)
        return out

    @classmethod
    def _refined_score(
        cls, two_theta: np.ndarray, intensity: np.ndarray, seed: np.ndarray | None, truth: Truth
    ) -> dict:
        result = CandidateRefinement.refine(two_theta, intensity, seed) if seed is not None else RefinedCell.failed()
        cell = cell_from_metric(np.linalg.inv(result.reciprocal_metric)) if result.ok else None
        if cell is None:
            return cls._empty(len(two_theta), truth)
        indexed = result.indexed
        score = ListCriteria.score(
            result.hkl[indexed],
            two_theta[indexed],
            intensity[indexed],
            truth.hkl,
            truth.two_theta,
            truth.cell,
            truth.primitives,
            cell=cell,
        )
        # the refined cell, so that a candidate can be re-scored without refining it again
        return dict(
            score,
            n_pred=len(two_theta),
            fom=result.figure_of_merit,
            Gs=[float(x) for x in metric_to_vector(result.reciprocal_metric)],
        )

    @classmethod
    def evaluate(cls, job: tuple[str, Sequence[tuple[np.ndarray, np.ndarray, Candidate]], bool, bool]) -> dict:
        """(identity, [(2theta, I, candidate), ...], unrefined, refined) -> {'raw': [scores], 'ref': [scores], 'n_c',
        'sid'}, with the truth of the active table (one pool task per structure)."""
        identity, items, unrefined, refined = job
        truth = TruthTable.active.truth(identity)
        out = {
            "raw": [],
            "ref": [],
            "n_c": max(ListCriteria.primitives_and_determinants(truth.primitives)[1]),
            "sid": identity,
        }
        for two_theta, intensity, candidate in items:
            scores = cls.score(
                np.asarray(two_theta, np.float64),
                np.asarray(intensity, np.float64),
                candidate,
                truth,
                unrefined,
                refined,
            )
            for mode in ("raw", "ref"):
                if scores[mode] is not None:
                    out[mode].append(scores[mode])
        return out

    @classmethod
    def evaluate_shared_peaks(cls, job: tuple[str, np.ndarray, np.ndarray, Sequence[Candidate], bool, bool]) -> dict:
        """(identity, 2theta, I, [candidates], unrefined, refined): `evaluate` with the same observed peaks for all
        candidates."""
        identity, two_theta, intensity, candidates, unrefined, refined = job
        return cls.evaluate((identity, [(two_theta, intensity, c) for c in candidates], unrefined, refined))
