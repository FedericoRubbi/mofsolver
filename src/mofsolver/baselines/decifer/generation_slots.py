# generation_slots.py
"""The candidate slot of one deCIFer generation file: its CIF parsed into a draw, or empty when the file is absent or
its CIF unusable."""

import gzip
import pickle
from pathlib import Path

from pymatgen.core import Structure

from mofsolver.evaluation.benchmark.candidate_slots import structure_draw


def slot(path: Path, counts: dict) -> dict:
    """The draw of one generation file ({} when absent or unusable); counts files, CIFs and parsed structures."""
    if not path.exists():
        return {}
    counts["file"] += 1
    with gzip.open(path) as handle:
        generation = pickle.load(handle)
    text = generation.get("cif_string_gen")
    if not text:
        return {}
    counts["cif"] += 1
    try:
        structure = Structure.from_str(text, fmt="cif")
    except Exception:  # noqa: BLE001  (an unreadable generation leaves its slot empty)
        return {}
    if len(structure) == 0:
        return {}
    counts["parsed"] += 1
    return structure_draw(structure, {"status": generation.get("status")})
