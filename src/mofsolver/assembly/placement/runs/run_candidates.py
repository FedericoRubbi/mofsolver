# run_candidates.py
"""Candidates of the draws of placement runs: slot k = TOP * draw + rank, rank in the order of the refinement
objective; raw = the placed start before relaxation, relaxed = after the restrained relaxation."""

import json
from pathlib import Path

import numpy as np


class RunCandidates:
    def __init__(self, top: int, targets: dict[str, int]) -> None:
        """targets: sample id -> benchmark target."""
        self.top, self.targets = top, targets
        self.raw, self.relaxed = {}, {}  # (target, k) -> {z, lat, frac, meta}

    @staticmethod
    def read_items(directory: Path, pattern: str) -> dict:
        items = {}
        for path in sorted(directory.glob(pattern)):
            items.update({item["id"]: item for item in json.loads(path.read_text())})
        return items

    def add_draw(self, directory: Path, draw: int) -> None:
        """Adds the TOP starts of every structure of one draw."""
        inputs = self.read_items(directory, "mace_in*.json")
        outputs = self.read_items(directory, "mace_out[0-9]*.json")
        for identifier, target in self.targets.items():
            placed = directory / f"{identifier.replace(':', '_')}.npz"
            if not placed.exists():
                continue
            for rank, start in enumerate(np.load(placed)["order"][: self.top]):
                key, k = f"{identifier}|{int(start)}", self.top * draw + rank
                if key not in inputs:
                    continue
                item, z = inputs[key], np.asarray(inputs[key]["z"], np.int64)
                meta = {"draw": draw, "start": int(start)}
                self.raw[(target, k)] = {
                    "z": z,
                    "lat": np.asarray(item["lattice"]),
                    "frac": np.asarray(item["frac"]),
                    "meta": meta,
                }
                result = outputs.get(key, {})
                if "restrained" in result:
                    stage = result["restrained"]
                    self.relaxed[(target, k)] = {
                        "z": z,
                        "lat": np.asarray(stage["lattice"]),
                        "frac": np.asarray(stage["frac"]),
                        "meta": meta | {"steps": stage["steps"]},
                    }
