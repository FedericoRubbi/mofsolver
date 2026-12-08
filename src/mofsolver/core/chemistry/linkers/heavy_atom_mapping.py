# heavy_atom_mapping.py
"""Correspondence between the heavy atoms of an RDKit molecule and the canonical positions of a linker type."""

import numpy as np
from rdkit import Chem

from mofsolver.core.chemistry.elements import HYDROGEN

from .canonical_form import CanonicalForm


def heavy_atom_mapping(molecule: Chem.Mol, type_record: dict) -> tuple[np.ndarray | None, str]:
    """(canonical position of every RDKit heavy atom, 'ok'), or (None, reason) when the heavy skeletons differ. Both
    skeletons are brought to their canonical forms, which coincide exactly when the skeletons are isomorphic."""
    elements = np.asarray(type_record["z"], np.int64)
    heavy = [int(p) for p in type_record["heavy"]]
    row = {position: k for k, position in enumerate(heavy)}
    type_form = CanonicalForm.of(
        elements[heavy], [(row[i], row[j]) for i, j in type_record["edges"] if i in row and j in row]
    )
    rdkit_heavy = [atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() != HYDROGEN]
    if len(rdkit_heavy) != len(heavy):
        return None, "skeleton_size_mismatch"
    rdkit_row = {atom.GetIdx(): k for k, atom in enumerate(rdkit_heavy)}
    rdkit_edges = [
        (rdkit_row[bond.GetBeginAtomIdx()], rdkit_row[bond.GetEndAtomIdx()])
        for bond in molecule.GetBonds()
        if bond.GetBeginAtomIdx() in rdkit_row and bond.GetEndAtomIdx() in rdkit_row
    ]
    rdkit_form = CanonicalForm.of(np.asarray([atom.GetAtomicNum() for atom in rdkit_heavy], np.int64), rdkit_edges)
    if rdkit_form.identity != type_form.identity:
        return None, "skeleton_mismatch"
    type_row_at = np.empty(len(heavy), np.int64)  # canonical skeleton position -> heavy row of the type
    type_row_at[type_form.inverse] = np.arange(len(heavy))
    mapping = np.asarray([heavy[type_row_at[rdkit_form.inverse[k]]] for k in range(len(rdkit_heavy))], np.int64)
    return mapping, "ok"
