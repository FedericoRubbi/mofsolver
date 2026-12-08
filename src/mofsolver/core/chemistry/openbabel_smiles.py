# openbabel_smiles.py
"""Canonical SMILES of a molecule from Open Babel, from coordinates alone or from coordinates and a given bond graph."""

from collections.abc import Iterable, Sequence

import numpy as np
from ase.data import chemical_symbols


def smiles_from_coordinates(atomic_numbers: Sequence[int], positions: np.ndarray) -> str:
    """Bonds and bond orders perceived by Open Babel from an unwrapped molecule; '' when Open Babel fails."""
    assert np.shape(positions) == (len(atomic_numbers), 3)
    try:
        from openbabel import pybel

        pybel.ob.obErrorLog.SetOutputLevel(0)
        atoms = [
            f"{chemical_symbols[int(z)]} {x:.6f} {y:.6f} {w:.6f}"
            for z, (x, y, w) in zip(atomic_numbers, positions, strict=True)
        ]
        molecule = pybel.readstring("xyz", "\n".join([f"{len(atomic_numbers)}", "", *atoms]) + "\n")
        return molecule.write("can").strip().split("\t")[0]
    except Exception:  # noqa: BLE001
        return ""


def smiles_from_bonds(atomic_numbers: Sequence[int], positions: np.ndarray, bonds: Iterable[tuple[int, int]]) -> str:
    """Exactly the given single bonds; Open Babel perceives only the bond orders from the coordinates."""
    assert np.shape(positions) == (len(atomic_numbers), 3)
    from openbabel import openbabel, pybel

    pybel.ob.obErrorLog.SetOutputLevel(0)
    molecule = openbabel.OBMol()
    molecule.BeginModify()
    for z, position in zip(atomic_numbers, positions, strict=True):
        atom = molecule.NewAtom()
        atom.SetAtomicNum(int(z))
        atom.SetVector(float(position[0]), float(position[1]), float(position[2]))
    for i, j in bonds:
        molecule.AddBond(int(i) + 1, int(j) + 1, 1)
    molecule.EndModify()
    molecule.PerceiveBondOrders()
    return pybel.Molecule(molecule).write("can").strip().split("\t")[0]
