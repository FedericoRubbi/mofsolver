# placement_run.py
"""The first two phases of cli.predict.structure.place: geometric refinement of every start (GPU), hydrogen regrowth and
evaluation of every start (CPU pool)."""

import collections
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mofsolver import paths
from mofsolver.assembly.placement.geometric_refinement import place
from mofsolver.assembly.placement.oracle_start import oracle_init
from mofsolver.assembly.placement.placed_structure import PlacedStructure
from mofsolver.assembly.placement.placement_problem import PlacementProblem
from mofsolver.assembly.placement.pose_fit import points_of_sample, points_to_init
from mofsolver.core.chemistry.linkers.dataset_registry import dataset_registry
from mofsolver.core.representation.decoration.decorations import Decorations

from .panel_instance import PanelInstance, read_panel
from .placement_settings import PlacementSettings
from .start_evaluation import StartEvaluation


class PlacementRun:
    def __init__(self, settings: PlacementSettings) -> None:
        self.settings, self.out = settings, Path(settings.out)
        dims = settings.dims.split(",")
        panel = read_panel(paths.cache() / f"panel_{settings.panel}.json")
        self.entries = [
            dict(e, group=f"dim{e['dim']}", lattice=e.get("lattice", "n/a")) for e in panel if str(e["dim"]) in dims
        ][: settings.limit]
        self.records = {}

    def place_all(self) -> list[PlacedStructure]:
        settings = self.settings
        connectivity = settings.connectivity
        generated = np.load(connectivity, allow_pickle=True) if connectivity != "reference" else None
        points = np.load(settings.init, allow_pickle=True) if settings.init not in ("random", "oracle") else None
        placed = []
        for entry in self.entries:
            instance, identifier = PanelInstance.load(entry), entry["sample_id"]
            record = {"sample_id": identifier, "group": entry["group"], "dim": entry["dim"]}
            record |= {"n_atoms": len(instance.reference.atomic_numbers), "lattice_stratum": entry["lattice"]}
            self.records[identifier] = record
            decorations, reason = self.decorations(identifier, instance, generated)
            problem = None if reason else PlacementProblem(instance.reference.row, decorations, dataset_registry())
            lattice = instance.lattice(settings.cell)
            reason = reason or self.unplaceable(record, problem, lattice, points)
            if reason:
                record["skipped"] = reason
                continue
            result = self.refine(record, instance, problem, lattice, points[identifier] if points is not None else None)
            placed.append(
                PlacedStructure(identifier, entry, instance, lattice, result["core_frac"], decorations, problem)
            )
            seconds, best = record["place_seconds"], result["loss"].min()
            print(
                identifier,
                entry["group"],
                record["n_atoms"],
                "atoms",
                f"{seconds}s",
                f"best loss {best:.3g}",
                flush=True,
            )
        return placed

    @staticmethod
    def decorations(
        identifier: str, instance: PanelInstance, generated: object
    ) -> tuple[Decorations | None, str | None]:
        """The deposited decorations, or those of the generated connectivity, with the reason it cannot be placed."""
        if generated is None:
            return instance.reference.decorations, None
        if f"{identifier}|A" not in generated.files:
            return None, "no_generated_graph"
        return Decorations.of_graph(instance.reference.row, generated[f"{identifier}|A"], generated[f"{identifier}|C"])

    def unplaceable(
        self, record: dict, problem: PlacementProblem, lattice: np.ndarray | None, points: object
    ) -> str | None:
        """Why a supported graph cannot be refined; otherwise records its supplied pairs and connectivity."""
        if not problem.ok:
            return "no conformer for a ligand"
        if lattice is None:
            return "no_bragg_cell"
        record["n_supplied_pairs"], record["connectivity"] = len(problem.all_pairs), self.settings.connectivity
        return "no_points" if points is not None and record["sample_id"] not in points.files else None

    def refine(
        self, record: dict, instance: PanelInstance, problem: PlacementProblem, lattice: np.ndarray, points: object
    ) -> dict:
        settings, init, conformers = self.settings, None, None
        if settings.init == "oracle":
            init, conformers = oracle_init(
                problem, instance.reference, lattice, settings.starts, noise_A=settings.noise, seed=settings.seed
            )
        elif points is not None:
            point_sets = [points_of_sample(problem, sample) for sample in points[: settings.starts]]
            init, conformers, residuals = points_to_init(problem, lattice, point_sets)
            record["kabsch_rmsd_median"] = float(np.median(residuals)) if residuals.size else None
        start = time.time()
        result = place(
            problem,
            lattice,
            settings.starts,
            settings.steps,
            settings.lr,
            settings.seed,
            init=init,
            conf_choice=conformers,
        )
        record.update(place_seconds=round(time.time() - start, 2), evals=result["evals"], loss=result["loss"].tolist())
        record["terms"] = {name: value.tolist() for name, value in result["terms"].items()}
        record["order"] = np.argsort(result["loss"]).tolist()
        return result

    def evaluate_starts(self, placed: list[PlacedStructure]) -> tuple[list[PlacedStructure], dict]:
        """Regrows and evaluates every start; writes <id>.npz (all atoms of every start, lattice, z, order)."""
        tasks = [
            (structure.entry, structure.decorations, structure.lattice, core)
            for structure in placed
            for core in structure.starts
        ]
        with Pool(self.settings.workers) as pool:
            evaluated = pool.map(StartEvaluation(), tasks, chunksize=self.settings.starts)
        before, complete, position = collections.defaultdict(dict), [], 0
        for structure in placed:
            atoms = []
            for start in range(len(structure.starts)):
                fractional, result = evaluated[position]
                result.pop("m", None)
                before[structure.identifier][start], position = result, position + 1
                atoms.append(fractional)
            complete.append(structure._replace(starts=atoms))
            order = np.asarray(self.records[structure.identifier]["order"])
            path = self.out / f"{structure.identifier.replace(':', '_')}.npz"
            np.savez_compressed(
                path,
                frac=np.asarray(atoms, np.float32),
                lattice=structure.lattice,
                z=structure.instance.reference.atomic_numbers,
                order=order,
            )
        return complete, before
