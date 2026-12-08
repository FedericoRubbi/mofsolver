# linker_conformers.py
"""Conformers, rotatable torsions and Morgan fingerprint of one linker type (RDKit): up to 8 ETKDG conformers relaxed
with MMFF, heavy atoms only as in the crystal, each centred on its centroid."""

import contextlib

import numpy as np

from .record_linkers import MAX_LINKER_ATOMS

CONFORMERS = 8
MAX_TORSIONS = 24
FINGERPRINT_BITS, FINGERPRINT_RADIUS = 512, 2
SEED, PRUNE_RMS, MMFF_ITERATIONS = 0xF00D, 0.25, 300


def torsion_quadruple(molecule: object, b: int, c: int, kept: int) -> np.ndarray | None:
    """(a, b, c, d) spanning the rotatable bond b-c, all among the first `kept` atoms."""
    if b >= kept or c >= kept:
        return None
    a = next(
        (x.GetIdx() for x in molecule.GetAtomWithIdx(b).GetNeighbors() if x.GetIdx() != c and x.GetIdx() < kept), None
    )
    d = next(
        (x.GetIdx() for x in molecule.GetAtomWithIdx(c).GetNeighbors() if x.GetIdx() != b and x.GetIdx() < kept), None
    )
    return None if a is None or d is None else np.array([a, b, c, d], dtype=np.int16)


def conformers(smiles: str) -> dict:
    """conf [8, 96, 3], conf_z, conf_n, tors [24, 4], n_tors; raises when the SMILES gives no conformer."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Lipinski import RotatableBondSmarts

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("unsanitisable")
    molecule = Chem.AddHs(molecule)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed, parameters.pruneRmsThresh = SEED, PRUNE_RMS
    identifiers = list(AllChem.EmbedMultipleConfs(molecule, numConfs=CONFORMERS, params=parameters))
    if not identifiers:
        raise ValueError("no conformer")
    AllChem.MMFFOptimizeMoleculeConfs(molecule, maxIters=MMFF_ITERATIONS)
    molecule = Chem.RemoveHs(molecule)
    numbers = np.array([atom.GetAtomicNum() for atom in molecule.GetAtoms()], dtype=np.int16)
    kept = min(len(numbers), MAX_LINKER_ATOMS)
    positions = np.zeros((CONFORMERS, MAX_LINKER_ATOMS, 3), dtype=np.float32)
    for j in range(CONFORMERS):  # fewer conformers than 8 (pruned duplicates) repeat the last one
        conformer = np.asarray(
            molecule.GetConformer(identifiers[min(j, len(identifiers) - 1)]).GetPositions(), dtype=np.float32
        )[:kept]
        positions[j, :kept] = conformer - conformer.mean(0, keepdims=True)
    torsions, count = np.zeros((MAX_TORSIONS, 4), dtype=np.int16), 0
    for b, c in molecule.GetSubstructMatches(RotatableBondSmarts):
        if count >= MAX_TORSIONS:
            break
        quadruple = torsion_quadruple(molecule, b, c, kept)
        if quadruple is not None:
            torsions[count], count = quadruple, count + 1
    return {"conf": positions, "conf_z": numbers[:kept], "conf_n": kept, "tors": torsions, "n_tors": count}


def build_linker(smiles: str) -> dict:
    """{"smiles", "ok"} with fp, n_heavy, n_rings when the fingerprint exists (ok) and the conformer fields when the
    embedding succeeds."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    record = {"smiles": smiles, "ok": False}
    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        return record
    try:
        molecule.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(molecule)
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS)
        bits = generator.GetFingerprint(molecule)
    except Exception:  # noqa: BLE001  (RDKit raises its own exception types on unusual chemistry)
        return record
    fingerprint = np.zeros(FINGERPRINT_BITS, dtype=np.uint8)
    fingerprint[list(bits.GetOnBits())] = 1
    try:
        rings = rdMolDescriptors.CalcNumRings(molecule)
    except Exception:  # noqa: BLE001
        rings = 0
    record.update(fp=fingerprint, n_heavy=molecule.GetNumAtoms(), n_rings=rings, ok=True)
    with contextlib.suppress(Exception):  # no 3D structure: the linker keeps its fingerprint only
        record.update(conformers(smiles))
    return record
