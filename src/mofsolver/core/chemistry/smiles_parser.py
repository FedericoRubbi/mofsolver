# smiles_parser.py
"""RDKit molecule of a linker SMILES, with the one repair needed by the SMILES Open Babel perceives from coordinates."""

from rdkit import Chem, RDLogger

from .elements import OXYGEN

OXO_ACID_CENTRES = (6, 16, 15)  # C, S, P


def parse_smiles(smiles: str) -> tuple[Chem.Mol | None, str]:
    """(molecule, 'ok') or (None, reason). A SMILES that fails sanitisation is retried after
    `_charge_terminal_oxygen_radicals`."""
    RDLogger.DisableLog("rdApp.*")
    if not smiles:
        return None, "smiles_missing"
    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        return None, "smiles_unparsable"
    try:
        Chem.SanitizeMol(molecule)
        return molecule, "ok"
    except Exception:  # noqa: BLE001
        pass
    try:
        molecule = Chem.MolFromSmiles(smiles, sanitize=False)
        molecule.UpdatePropertyCache(strict=False)
        repaired = _charge_terminal_oxygen_radicals(molecule)
        if repaired is None:
            return None, "smiles_unsanitisable"
        Chem.SanitizeMol(repaired)
        return repaired, "ok"
    except Exception:  # noqa: BLE001
        return None, "smiles_unsanitisable"


def _charge_terminal_oxygen_radicals(molecule: Chem.Mol) -> Chem.Mol | None:
    """A terminal O radical on a C, S or P that also bears a double-bonded O becomes O-; None when nothing changes."""
    editable = Chem.RWMol(molecule)
    changed = False
    for atom in editable.GetAtoms():
        if atom.GetAtomicNum() != OXYGEN or atom.GetDegree() != 1 or atom.GetNumRadicalElectrons() != 1:
            continue
        centre = atom.GetNeighbors()[0]
        oxo = any(
            bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetOtherAtom(centre).GetAtomicNum() == OXYGEN
            for bond in centre.GetBonds()
        )
        if centre.GetAtomicNum() in OXO_ACID_CENTRES and oxo:
            atom.SetNumRadicalElectrons(0)
            atom.SetFormalCharge(-1)
            changed = True
    return editable.GetMol() if changed else None
