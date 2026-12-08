# training_set.py
"""The Fair-MOF training structures the compared methods are trained on: those of at most 256 atoms."""

from mofsolver import paths
from mofsolver.utils.io.json_lines import read_json_lines

MAX_TRAINING_ATOMS = 256


def training_atoms() -> list[int]:
    """Numbers of atoms of the Fair-MOF training structures the compared methods are trained on."""
    rows = read_json_lines(paths.records("fairmof") / "MANIFEST.jsonl.gz")
    return [row["n_atoms"] for row in rows if row["split"] == "train" and row["n_atoms"] <= MAX_TRAINING_ATOMS]
