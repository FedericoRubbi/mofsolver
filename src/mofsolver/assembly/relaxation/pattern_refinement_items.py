# pattern_refinement_items.py
"""Inputs of the refinement against the pattern: one item per candidate {key, z, lat, frac, y} with the target pattern;
MOFSolver's candidates keep their connectivity restraint (the restraint fields of their relaxation input)."""

import json
from pathlib import Path

import numpy as np

from mofsolver import paths
from mofsolver.assembly.placement.runs.panel_instance import read_panel
from mofsolver.evaluation.benchmark.benchmark_dataset import SPLIT_OF, BenchmarkDataset
from mofsolver.utils.io.candidate_file import CandidateFile

DRAWS = 5
RESTRAINT_FIELDS = ("metal", "restraints", "bonded", "restraint")


def refinement_directory(dataset: str, panel: str) -> Path:
    directory = paths.DATA / f"refine/{dataset}_{panel}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def mofsolver_restraints(dataset: str, panel: str) -> dict:
    """(target, draw, start) -> MOFSolver's relaxation input (mace_in*.json of its benchmark runs)."""
    name = f"bench_{dataset}_{panel}"
    targets = {
        entry["sample_id"]: int(entry["bench_idx"]) for entry in read_panel(paths.cache(dataset) / f"panel_{name}.json")
    }
    out = {}
    for draw in range(DRAWS):
        for path in sorted((paths.runs(dataset) / f"bench/{name}_pred_d{draw}").glob("mace_in*.json")):
            for item in json.loads(path.read_text()):
                identifier, start = item["id"].rsplit("|", 1)
                if identifier in targets:
                    out[(targets[identifier], draw, int(start))] = item
    return out


def prepare(dataset: str, panel: str, method: str, stage: str, tag: str) -> Path:
    """Writes <method>__<tag>.in.jsonl from the candidates of `stage`."""
    split, benchmark = SPLIT_OF.get(panel, panel), BenchmarkDataset(dataset)
    restraints = mofsolver_restraints(dataset, panel) if method.startswith("mofsolver") else {}
    patterns, target = {}, refinement_directory(dataset, panel) / f"{method}__{tag}.in.jsonl"
    with open(target, "w") as handle:
        for candidate in CandidateFile(dataset, panel, method, stage).read():
            if candidate.get("z") is None:
                continue
            t = candidate["target"]
            if t not in patterns:
                patterns[t] = benchmark.reference(split, t).intensity.tolist()
            item = {"key": f"{t}:{candidate['k']}", "z": np.asarray(candidate["z"]).tolist()}
            item |= {
                "lat": np.asarray(candidate["lat"]).tolist(),
                "frac": np.asarray(candidate["frac"]).tolist(),
                "y": patterns[t],
            }
            if method.startswith("mofsolver"):  # MOFSolver: the connectivity restraint is retained
                meta = candidate.get("meta") or {}
                relaxation = restraints[(t, int(meta["draw"]), int(meta["start"]))]
                item |= {field: relaxation.get(field, [] if field != "restraint" else {}) for field in RESTRAINT_FIELDS}
            handle.write(json.dumps(item) + "\n")
    return target
