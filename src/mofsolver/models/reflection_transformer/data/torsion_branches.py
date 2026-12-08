# torsion_branches.py
"""The atoms each rotatable torsion of a linker moves: those connected to c once the bond b-c is cut. A bond in a ring
does not split the molecule and moves nothing."""

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph

from .linker_conformers import MAX_TORSIONS
from .record_linkers import MAX_LINKER_ATOMS


def torsion_branches(job: tuple[int, str, np.ndarray, int, int]) -> tuple[int, np.ndarray]:
    """(row, SMILES, torsions [24, 4], torsion count, atom count) -> (row, moved atoms [24, 96] uint8), in the atom
    order of the conformers."""
    row, smiles, torsions, torsion_count, atom_count = job
    out = np.zeros((MAX_TORSIONS, MAX_LINKER_ATOMS), dtype=np.uint8)
    if torsion_count == 0 or atom_count < 4:
        return row, out
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return row, out
        adjacency = Chem.GetAdjacencyMatrix(Chem.RemoveHs(Chem.AddHs(molecule))).astype(bool)  # the conformer order
        kept = min(adjacency.shape[0], atom_count, MAX_LINKER_ATOMS)
        adjacency = adjacency[:kept, :kept]
        for torsion in range(int(torsion_count)):
            b, c = int(torsions[torsion, 1]), int(torsions[torsion, 2])
            if b >= kept or c >= kept:
                continue
            cut = adjacency.copy()
            cut[b, c] = cut[c, b] = False
            _, component = scipy.sparse.csgraph.connected_components(scipy.sparse.csr_matrix(cut), directed=False)
            side = component == component[c]
            if not side[b] and not side.all():
                out[torsion, :kept] = side
    except Exception:  # noqa: BLE001  (RDKit raises its own exception types on unusual chemistry)
        pass
    return row, out
