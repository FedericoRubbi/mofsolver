# record_entry.py
"""A record -> an entry of XRDSol's training database: the reflections of 0-90 degrees (plus the window of the profile)
recomputed with pymatgen and broadened with XRDSol's own Voigt profile, in the Niggli cell."""

import gzip
import pickle

import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Lattice, Structure

from mofsolver.utils.parallel.time_limit import TimeLimit
from mofsolver.utils.parallel.time_limit_error import TimeLimitError

from .released import CRYSTAL_SYSTEMS, TWO_THETA_MAX, TWO_THETA_MIN, lattice_params, render_profile

WINDOW = 4.0
SECONDS = 300
MAX_Z = 100


def entry(record: dict, position: int, max_atoms: int) -> tuple[dict | None, str | None]:
    """(entry, None) or (None, the reason the record is dropped)."""
    z = np.asarray(record["atom_type"], dtype=np.int64)  # [N]
    if len(z) > max_atoms:
        return None, "too_many_atoms"
    if z.min() < 1 or z.max() > MAX_Z:
        return None, "atomic_number_out_of_range"
    lattice = Lattice(np.asarray(record["lattice_matrix"], float))
    structure = Structure(lattice, z.tolist(), np.asarray(record["atom_frac_pos"], float), to_unit_cell=True)
    structure = structure.get_reduced_structure("niggli")
    if len(structure) != len(z):
        return None, "atom_count_changed"
    reflections = XRDCalculator().get_pattern(
        structure, scaled=False, two_theta_range=(TWO_THETA_MIN, TWO_THETA_MAX + WINDOW)
    )
    positions, heights = np.asarray(reflections.x, float), np.asarray(reflections.y, float)  # [R]
    in_window = int(((positions >= TWO_THETA_MIN) & (positions <= TWO_THETA_MAX)).sum())
    if in_window == 0:
        return None, "no_reflections_in_window"
    profile = render_profile(positions, heights, window=WINDOW)
    if not np.all(np.isfinite(profile)) or profile.max() <= 0:
        return None, "degenerate_profile"
    matrix = np.asarray(structure.lattice.matrix, float)  # [3, 3]
    lengths, angles = lattice_params(matrix)
    system = str(record.get("crystal_system", "triclinic"))
    out = {"mof_id": str(record.get("filename", f"rec-{position}")), "src_index": int(position)}
    out |= {
        "num_atoms": int(len(structure)),
        "atom_types": np.array([site.specie.Z for site in structure], dtype=np.int16),
    }
    out["frac_coords"] = np.mod(np.asarray(structure.frac_coords, float), 1.0).astype(np.float32)
    out |= {"lengths": lengths.astype(np.float32), "angles": angles.astype(np.float32)}
    out |= {"lattice_matrix": matrix.astype(np.float32), "xrd": (profile / profile.max()).astype(np.float32)}
    out |= {"crystal_system": system if system in CRYSTAL_SYSTEMS else "triclinic"}
    return out | {"space_group": int(record.get("space_group", 0) or 0), "n_sticks_in_window": in_window}, None


def convert(item: tuple[bytes, int, int]) -> tuple[dict | None, str | None]:
    """(stored record, position, max atoms) -> entry(...); every failure is counted, none is silent."""
    stored, position, max_atoms = item
    try:
        with TimeLimit(SECONDS):
            return entry(pickle.loads(gzip.decompress(stored)), position, max_atoms)
    except TimeLimitError:
        return None, "timeout"
    except Exception as error:  # noqa: BLE001
        return None, f"error:{type(error).__name__}"
