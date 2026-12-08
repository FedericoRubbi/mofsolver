# candidate_file.py
"""Candidate files candidates/<dataset>_<panel>/<method>__<stage>.jsonl.gz: one JSON object per slot {row, dataset,
panel, target, k, stage, z, lat (rows a, b, c), frac, meta}. A slot without a candidate has z = null and fails every
criterion. Stages: raw, relaxed, refined, refined_strong."""

import gzip
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from mofsolver import paths

DECIMALS = 6


class CandidateFile:
    def __init__(self, dataset: str, panel: str, method: str, stage: str) -> None:
        self.dataset, self.panel, self.method, self.stage = dataset, panel, method, stage
        self.path = paths.DATA / "candidates" / f"{dataset}_{panel}" / f"{method}__{stage}.jsonl.gz"

    def read(self) -> list[dict]:
        """Slots with z as int64 and lat, frac as float64 arrays."""
        slots = []
        with gzip.open(self.path, "rt") as handle:
            for line in handle:
                slot = json.loads(line)
                for key, dtype in (("z", np.int64), ("lat", np.float64), ("frac", np.float64)):
                    if slot[key] is not None:
                        slot[key] = np.asarray(slot[key], dtype)
                slots.append(slot)
        return slots

    def write(self, items: Iterable[dict]) -> Path:
        """Each item has target, k and optionally z, lat, frac (wrapped) and meta; values are rounded to six
        decimals."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(self.path, "wt") as handle:
            for item in items:
                present = item.get("z") is not None
                slot = dict(
                    row=self.method,
                    dataset=self.dataset,
                    panel=self.panel,
                    target=int(item["target"]),
                    k=int(item["k"]),
                    stage=self.stage,
                    z=[int(v) for v in item["z"]] if present else None,
                    lat=None if item.get("lat") is None else np.asarray(item["lat"], float).round(DECIMALS).tolist(),
                    frac=None
                    if item.get("frac") is None
                    else (np.asarray(item["frac"], float) % 1.0).round(DECIMALS).tolist(),
                    meta=item.get("meta", {}),
                )
                handle.write(json.dumps(slot) + "\n")
        return self.path
