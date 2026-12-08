# record_linkers.py
"""Linkers of a record (mofstructure): the distinct ones by SMILES, each with its atoms centred on their centroid."""

import gzip
import pickle

import numpy as np

MAX_LINKERS = 4  # distinct linkers kept per structure (p99 = 3)
MAX_LINKER_ATOMS = 96  # p99 = 69, max seen 112


def record_linkers(blob: bytes) -> tuple[str | None, list | str]:
    """(record name, [(SMILES, Z [n], positions [n, 3]), ...]) of a gzipped record pickle, or (None, error). Linkers of
    more than MAX_LINKER_ATOMS atoms keep their heaviest atoms."""
    try:
        from ase import Atoms
        from mofstructure import mofdeconstructor

        record = pickle.loads(gzip.decompress(blob))
        atoms = Atoms(
            numbers=np.asarray(record["atom_type"], dtype=np.int64),
            scaled_positions=np.asarray(record["atom_frac_pos"], dtype=np.float64),
            cell=np.asarray(record["lattice_matrix"], dtype=np.float64),
            pbc=True,
        )
        components, units, porphyrins, regions, _ = mofdeconstructor.ligands_and_metal_clusters(atoms)
        _, linkers, _ = mofdeconstructor.find_unique_building_units(
            components, units, atoms, porphyrins, regions, wrap_system=False, cheminfo=True
        )
        out, seen = [], set()
        for linker in linkers:
            smiles = linker.info.get("smi", "") if hasattr(linker, "info") else ""
            smiles = smiles.strip().split()[0] if isinstance(smiles, str) and smiles.strip() else ""
            if not smiles or smiles in ("?", "*") or smiles in seen:
                continue
            seen.add(smiles)
            numbers = np.asarray(linker.get_atomic_numbers(), dtype=np.int16)
            positions = np.asarray(linker.get_positions(), dtype=np.float64)
            if len(numbers) > MAX_LINKER_ATOMS:
                keep = np.sort(np.argsort(-numbers)[:MAX_LINKER_ATOMS])
                numbers, positions = numbers[keep], positions[keep]
            out.append((smiles, numbers, (positions - positions.mean(0, keepdims=True)).astype(np.float32)))
        return str(record["filename"]), out
    except Exception as error:  # noqa: BLE001  (mofstructure fails in many ways on unusual frameworks; recorded)
        return None, f"{type(error).__name__}: {error}"
