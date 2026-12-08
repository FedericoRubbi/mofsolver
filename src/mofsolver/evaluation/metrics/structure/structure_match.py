# structure_match.py
"""Structure match with pymatgen's StructureMatcher: the RMS distance at a site tolerance, and equality at the
defaults."""

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

LENGTH_TOLERANCE, ANGLE_TOLERANCE = 0.3, 10


class StructureMatch:
    """`rms` uses ltol 0.3, angle_tol 10 deg, primitive cells and supercells; `same` uses the defaults (ltol 0.2,
    stol 0.3, angle_tol 5 deg). A failure inside pymatgen counts as no match."""

    @staticmethod
    def rms(first: Structure, second: Structure, site_tolerance: float) -> float | None:
        matcher = StructureMatcher(
            stol=site_tolerance,
            ltol=LENGTH_TOLERANCE,
            angle_tol=ANGLE_TOLERANCE,
            primitive_cell=True,
            attempt_supercell=True,
        )
        try:
            distance = matcher.get_rms_dist(first, second)
        except Exception:  # noqa: BLE001
            return None
        return None if distance is None else float(distance[0])

    @staticmethod
    def same(first: Structure, second: Structure, matcher: StructureMatcher | None = None) -> bool:
        try:
            return bool((matcher or StructureMatcher()).fit(first, second))
        except Exception:  # noqa: BLE001
            return False
