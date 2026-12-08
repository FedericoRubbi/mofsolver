# result_files.py
"""Per-candidate result files of one method and stage under results/: scores, uniqueness groups, coarse-graph
certificates and energies. A file may be stored compressed (.gz); an absent file is empty."""

import gzip
import json
from pathlib import Path

from mofsolver import paths

KINDS = {"scores": "", "unique": ".unique", "topo": ".topo"}


class ResultFiles:
    def __init__(self, dataset: str, panel: str, method: str, stage: str) -> None:
        self.directory = f"{dataset}_{panel}"
        self.name = f"{method}__{stage}"

    def path(self, kind: str) -> Path:
        if kind == "energy":
            return paths.RESULTS / f"energy/{self.directory}/{self.name}.jsonl"
        return paths.RESULTS / f"scores/{self.directory}/{self.name}{KINDS[kind]}.jsonl"

    def rows(self, kind: str) -> list[dict]:
        return self.read_lines(self.path(kind))

    def by_slot(self, kind: str) -> dict[tuple[int, int], dict]:
        return {(row["target"], row["k"]): row for row in self.rows(kind)}

    def energies(self) -> dict[tuple[int, int], float | None]:
        """(target, k) -> relaxed energy in eV/atom (None when not computed)."""
        out = {}
        for row in self.rows("energy"):
            target, k = map(int, row["key"].split(":"))
            out[(target, k)] = row.get("e_relax")
        return out

    @staticmethod
    def read_lines(path: Path) -> list[dict]:
        if path.exists():
            return [json.loads(line) for line in open(path)]
        compressed = path.with_name(path.name + ".gz")
        return [json.loads(line) for line in gzip.open(compressed, "rt")] if compressed.exists() else []
