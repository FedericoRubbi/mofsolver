# start_evaluation.py
"""Validity of a placed or relaxed start (the independent evaluator), and the worker that regrows the hydrogens of a
start and evaluates it; tasks come grouped by structure, so a worker keeps the problem of the last structure."""

from typing import ClassVar

import numpy as np

from mofsolver.assembly.placement.hydrogen_regrowth import full_structure
from mofsolver.assembly.placement.placement_problem import PlacementProblem
from mofsolver.core.chemistry.linkers.dataset_registry import dataset_registry
from mofsolver.core.representation.decoration.decorations import Decorations
from mofsolver.evaluation.metrics.structure.geometry_judgement import judge
from mofsolver.evaluation.metrics.structure.geometry_measurement import GeometryMeasurement
from mofsolver.evaluation.metrics.structure.validity import THRESHOLDS

from .panel_instance import PanelInstance


def evaluate(task: tuple) -> dict:
    """(z, lattice, fractional, supplied pairs, linker of every atom) -> {valid, checks, pair_recall, min_nonbonded,
    realised_dim, m: the raw measurements}."""
    measurement = GeometryMeasurement(*task).measure()
    checks = judge(measurement, THRESHOLDS)
    return {
        "valid": checks["valid"],
        "checks": checks,
        "pair_recall": measurement.get("pair_recall"),
        "min_nonbonded": measurement.get("min_nonbonded_ratio"),
        "realised_dim": measurement.get("realised_dim"),
        "m": measurement,
    }


class StartEvaluation:
    cached: ClassVar[dict] = {}  # sample id -> (instance, problem) of the last structure

    def __call__(self, task: tuple[dict, Decorations, np.ndarray, np.ndarray]) -> tuple[np.ndarray, dict]:
        """(entry, decorations, lattice, core [n_core, 3]) -> (all atoms [N, 3] float32, evaluation)."""
        entry, decorations, lattice, core = task
        identifier, cached = entry["sample_id"], StartEvaluation.cached
        if identifier not in cached:
            instance = PanelInstance.load(entry)
            cached.clear()
            cached[identifier] = (instance, PlacementProblem(instance.reference.row, decorations, dataset_registry()))
        instance, problem = cached[identifier]
        fractional, _ = full_structure(problem, lattice, core)
        task = (instance.reference.atomic_numbers, lattice, fractional, problem.all_pairs, instance.ligand_of)
        return fractional.astype(np.float32), evaluate(task)
