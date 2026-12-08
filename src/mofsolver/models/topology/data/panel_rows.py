# panel_rows.py
"""The rows of a benchmark panel (cache/panel_<name>.json) from the points cache of its split, with the predicted
cell of every target when asked."""

import json

import numpy as np

from mofsolver import paths
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.representation.coarse.candidate_relations import CandidateRelations


def panel_rows(panel: str, cell: str, limit: int | None = None) -> tuple[list[dict], list[str], list[dict]]:
    """(rows, ids missing a row or a predicted cell, panel entries)."""
    stored = json.loads((paths.cache() / f"panel_{panel}.json").read_text())
    entries = stored["panel"][:limit]
    rows_of = {
        r["sample_id"]: r for r in np.load(paths.cache() / f"joint_{stored['split']}.npy", allow_pickle=True).tolist()
    }
    rows, missing = [], []
    for entry in entries:
        row = rows_of.get(entry["sample_id"])
        if row is None or (cell == "pred" and not entry.get("cell_pred")):
            missing.append(entry["sample_id"])
            continue
        row = dict(row)
        if cell == "pred":
            row["cell_pred"] = np.asarray(entry["cell_pred"], np.float32)
        rows.append(row)
    return rows, missing, entries


def registry_lookups() -> tuple[dict, CandidateRelations]:
    """(automorphisms of every linker type, candidate relations) of the registries of the three splits."""
    registry = LinkerRegistry.load_merged(paths.cache() / f"registry_{s}.json" for s in ("train", "val", "test"))
    return {i: np.asarray(t["aut"], np.int64) for i, t in registry.types.items()}, CandidateRelations(registry)
