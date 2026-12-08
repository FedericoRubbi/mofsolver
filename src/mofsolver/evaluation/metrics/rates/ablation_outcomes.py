# ablation_outcomes.py
"""Per-instance outcomes of a placement run for the ablation table, their counts, and the exact McNemar test of two
runs on their common instances."""

import collections
import json
from pathlib import Path

from scipy.stats import binomtest

ZERO = 1e-6  # objective below which the best start realises the connectivity exactly
COUNTED = ("valid", "valid1", "pre1", "pre8", "free", "zero")
DIMENSIONS = (1, 2, 3)


def run_outcomes(run: str | Path, k: int, panel: dict) -> dict:
    """sample id -> {valid (valid_restrained@k), valid1, pre1, pre8 (valid_pre@k), free, zero, failure, dim,
    lattice}."""
    out = {}
    for row in json.loads((Path(run) / "summary.json").read_text())["rows"]:
        identifier = row["sample_id"]
        best = min(row["loss"]) if row.get("loss") else None
        failure = None
        if not row.get(f"valid_restrained@{k}"):
            exact = best is not None and best < ZERO
            failure = row.get("skipped", "zero_loss_invalid_after_mace" if exact else "no_zero_loss")
        out[identifier] = {
            "valid": bool(row.get(f"valid_restrained@{k}")),
            "valid1": bool(row.get("valid_restrained@1")),
            "pre1": bool(row.get("valid_pre@1")),
            "pre8": bool(row.get(f"valid_pre@{k}")),
            "free": bool(row.get(f"valid_free@{k}")),
            "zero": best is not None and best < ZERO,
            "failure": failure,
            "dim": panel[identifier]["dim"],
            "lattice": panel[identifier].get("lattice"),
        }
    return out


def mcnemar(first: dict, second: dict, key: str = "valid") -> dict:
    """Exact McNemar test (binomial on the discordant instances) of the outcome `key`."""
    common = sorted(set(first) & set(second))
    first_only = sum(first[s][key] and not second[s][key] for s in common)
    second_only = sum(second[s][key] and not first[s][key] for s in common)
    discordant = first_only + second_only
    return {
        "n": len(common),
        "first": sum(first[s][key] for s in common),
        "second": sum(second[s][key] for s in common),
        "first_only": first_only,
        "second_only": second_only,
        "p": float(binomtest(first_only, discordant, 0.5).pvalue) if discordant else 1.0,
    }


def counts(outcomes: dict) -> dict:
    """The counted outcomes overall and by dimension, and the failure reasons."""
    rows = list(outcomes.values())
    by_dim = {}
    for d in DIMENSIONS:
        rows_d = [row for row in rows if row["dim"] == d]
        by_dim[d] = {
            "n": len(rows_d),
            "valid": sum(row["valid"] for row in rows_d),
            "zero": sum(row["zero"] for row in rows_d),
        }
    failures = collections.Counter(row["failure"] for row in rows if row["failure"])
    return (
        {"n": len(rows)}
        | {key: sum(row[key] for row in rows) for key in COUNTED}
        | {"by_dim": by_dim, "failures": dict(failures)}
    )


def comparison(first: dict, second: dict) -> dict:
    """The test overall, within every dimension (instances of the first run of that dimension) and on exact zeros."""
    by_dim = {f"dim{d}": mcnemar({s: r for s, r in first.items() if r["dim"] == d}, second) for d in DIMENSIONS}
    return {"all": mcnemar(first, second)} | by_dim | {"zero_loss": mcnemar(first, second, "zero")}
