# blocks.py
"""The block nodes of a coarse structure: every organic component becomes one node of its linker type, with its atoms
in the canonical order of the type, its candidate donors and its centroid."""

from typing import NamedTuple

import numpy as np

from mofsolver.core.chemistry.linkers.canonical_form import CanonicalForm
from mofsolver.core.chemistry.linkers.donor_candidates import DonorCandidates
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.chemistry.openbabel_smiles import smiles_from_coordinates


class Block(NamedTuple):
    type_id: str
    atoms: np.ndarray  # [m] int32, atom indices in the canonical order of the type
    candidates: np.ndarray  # [K - 1] int32, atom indices of the candidate donors (rank k)
    channel_count: int  # K: the candidate donors and the wildcard
    centroid: np.ndarray  # [3] fractional
    heavy_positions: np.ndarray | None  # [h, 3] float32 Cartesian positions of the heavy atoms


def coarse_block(
    component: list[int],
    atomic_numbers: np.ndarray,
    pairs: list[tuple[int, int]],
    fractional: np.ndarray,
    images: np.ndarray,
    lattice: np.ndarray,
    registry: LinkerRegistry,
    source: str,
    keep_geometry: bool,
) -> Block:
    """A new linker type is added to the registry, with the SMILES perceived from its first occurrence (source)."""
    type_id, canonical, inverse = CanonicalForm.of_component(atomic_numbers, pairs, component)
    record = registry.types.get(type_id)
    if record is None or "cand" not in record:
        record = registry.add(type_id, canonical, DonorCandidates.type_record(type_id, canonical))
    members = np.asarray(component)
    label = np.empty(len(members), np.int64)
    label[inverse] = np.arange(len(members))
    atoms = members[label]  # canonical position -> atom index
    unwrapped = (fractional[atoms] + images[atoms]) @ lattice  # [m, 3]
    if "smiles" not in record:
        record["smiles"] = smiles_from_coordinates(atomic_numbers[atoms], unwrapped)
        record["smiles_source"], record["smiles_from"] = "openbabel_xyz", source
    candidates = atoms[np.asarray(record["cand"], np.int64)] if record["cand"] else np.zeros(0, np.int64)
    centroid = (fractional[members] + images[members]).mean(0) % 1.0
    heavy = unwrapped[np.asarray(record["heavy"], np.int64)].astype(np.float32) if keep_geometry else None
    return Block(type_id, atoms.astype(np.int32), candidates.astype(np.int32), record["K"], centroid, heavy)
