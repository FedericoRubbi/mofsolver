# generated_draws.py
"""The draws of Xrd2MOF for one target: the first SLOTS readable CIFs <name>_<sites>_<draw>_sample*.cif of both
routes (single and dual linker), ordered by (draw, sites)."""

import re
from pathlib import Path

from pymatgen.core import Structure

from mofsolver.evaluation.benchmark.candidate_slots import structure_draw

SLOTS = 10


def target_draws(name: str, generation: Path) -> list[dict]:
    """The first SLOTS readable CIFs <name>_<sites>_<draw>_sample*.cif of both routes, ordered by (draw, sites)."""
    pattern = re.compile(rf"{re.escape(name)}_(\d+)_(\d+)_sample")
    files = [
        path
        for route in ("single", "dual")
        for path in sorted((generation / route / "cif").glob(f"{name}_*_sample_*.cif"))
    ]
    draws = []
    for path in sorted(files, key=lambda path: tuple(int(x) for x in pattern.match(path.name).groups()[::-1])):
        try:
            structure = Structure.from_file(str(path))
        except Exception:  # noqa: BLE001, S112  (an unreadable CIF is skipped)
            continue
        draws.append(structure_draw(structure, {"file": path.name}))
        if len(draws) == SLOTS:
            break
    return draws
