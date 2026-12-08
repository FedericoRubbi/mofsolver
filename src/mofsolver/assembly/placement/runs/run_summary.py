# run_summary.py
"""Per-structure outcomes of a placement run (validity of the K lowest-objective starts before relaxation and after
the restrained and the free stage), their rates overall and by group, dimension and lattice stratum, and the CIFs of
the best start."""

import collections
import contextlib
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure

STARTS_AT = (1, 8, 32, 64)
STAGES = ("restrained", "free")


def write_cif(z: np.ndarray, lattice: np.ndarray, fractional: np.ndarray, path: Path) -> None:
    with contextlib.suppress(Exception):  # a CIF is a convenience: a structure pymatgen cannot write has none
        Structure(Lattice(lattice), list(map(int, z)), np.asarray(fractional) % 1.0).to(filename=str(path))


def valid_at(order: list[int], valid: dict, k: int) -> bool:
    return bool(any(valid.get(start, False) for start in order[:k]))


def rate(rows: list[dict], key: str) -> float:
    return round(sum(bool(row.get(key)) for row in rows) / max(1, len(rows)), 4)


class RunSummary:
    def __init__(self, records: dict, before: dict, after: dict, relaxed: dict, top: int) -> None:
        """records: sample id -> record of the placement phase; before: sample id -> start -> evaluation; after:
        sample id -> stage -> start -> evaluation; relaxed: 'id|start' -> relaxation result; top: relaxed starts."""
        self.records, self.before, self.after, self.relaxed, self.top = records, before, after, relaxed, top

    def rows(self, directory: Path) -> list[dict]:
        """One row per structure; writes the CIFs of the best start before and after relaxation."""
        rows = []
        for identifier, record in self.records.items():
            if "skipped" in record:
                failed = {f"valid_pre@{k}": False for k in STARTS_AT}
                rows.append(record | failed | {f"valid_{stage}@{k}": False for stage in STAGES for k in (1, self.top)})
                continue
            order = record["order"]
            valid = {start: result["valid"] for start, result in self.before[identifier].items()}
            record.update({f"valid_pre@{k}": valid_at(order, valid, k) for k in STARTS_AT if k <= len(order)})
            for stage in STAGES:
                after = self.after[identifier][stage]
                relaxed = {start: after.get(start, {}).get("valid", False) for start in order[: self.top]}
                record[f"valid_{stage}@1"] = valid_at(order, relaxed, 1)
                record[f"valid_{stage}@{self.top}"] = valid_at(order, relaxed, self.top)
            best, free = order[0], self.after[identifier]["free"]
            record["best_pre_checks"] = self.before[identifier][best]["checks"]
            record["best_free_checks"] = free.get(best, {}).get("checks")
            record["best_realised_dim"] = free.get(best, {}).get("realised_dim")
            self.write_best(directory, identifier, best)
            rows.append(record)
        return rows

    def write_best(self, directory: Path, identifier: str, best: int) -> None:
        name = identifier.replace(":", "_")
        placed = np.load(directory / f"{name}.npz")
        write_cif(placed["z"], placed["lattice"], placed["frac"][best], directory / "cifs" / f"{name}_best_pre.cif")
        result = self.relaxed.get(f"{identifier}|{best}", {})
        if "free" in result:
            free = result["free"]
            write_cif(placed["z"], free["lattice"], free["frac"], directory / "cifs" / f"{name}_best_free.cif")

    def aggregate(
        self, rows: list[dict], starts: int, config: dict, relaxation_seconds: float
    ) -> tuple[dict, list[str]]:
        """(summary, the rate keys)."""
        keys = [f"valid_pre@{k}" for k in STARTS_AT if k <= starts] + [
            f"valid_{s}@{k}" for s in STAGES for k in (1, self.top)
        ]
        summary = {
            "n": len(rows),
            "skipped": sum("skipped" in row for row in rows),
            "config": config,
            "mace_seconds": round(relaxation_seconds, 1),
            "place_seconds_median": float(np.median([row["place_seconds"] for row in rows if "place_seconds" in row])),
            "all": {key: rate(rows, key) for key in keys},
        }
        for field in ("group", "dim", "lattice_stratum"):
            values = sorted({row[field] for row in rows}, key=str)
            groups = {value: [row for row in rows if row[field] == value] for value in values}
            summary["by_" + field] = {
                str(v): {"n": len(groups[v])} | {key: rate(groups[v], key) for key in keys} for v in values
            }
        failing = collections.Counter(
            check
            for row in rows
            if row.get("best_free_checks")
            for check, passed in row["best_free_checks"].items()
            if not passed and check != "valid"
        )
        summary["failing_checks_best_free"] = dict(failing)
        return summary, keys
