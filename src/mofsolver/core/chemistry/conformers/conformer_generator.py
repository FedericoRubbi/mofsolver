# conformer_generator.py
"""Conformers of a linker type from its SMILES: ETKDG embedding, force-field optimisation, pruning and diverse
selection."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from mofsolver.core.chemistry.elements import HYDROGEN
from mofsolver.core.chemistry.linkers.heavy_atom_mapping import heavy_atom_mapping
from mofsolver.core.chemistry.smiles_parser import parse_smiles
from mofsolver.core.geometry.kabsch import kabsch

from .conformers import Conformers


class ConformerGenerator:
    n_embedded = 32
    embedding_prune_rmsd = 0.25  # A
    max_kept = 8
    kept_min_rmsd = 0.5  # A
    seed = 0xF00D
    max_heavy = 96
    embedding_timeout = 60  # s; ETKDG cannot be interrupted by Python signals
    optimisation_iterations = 500

    @classmethod
    def of_type(cls, item: tuple[str, dict]) -> tuple[str, Conformers]:
        """(identity, conformers) of a (identity, type record) from its SMILES; an exception is the status."""
        identity, type_record = item
        try:
            return identity, cls().generate(type_record, type_record.get("smiles", ""))
        except Exception as error:  # noqa: BLE001
            return identity, Conformers(None, 0, f"error:{type(error).__name__}", "none")

    def generate(self, type_record: dict, smiles: str) -> Conformers:
        heavy = [int(p) for p in type_record["heavy"]]
        if len(heavy) > self.max_heavy:
            return Conformers(None, 0, "too_large", "none")
        molecule, reason = parse_smiles(smiles)
        if molecule is None:
            return Conformers(None, 0, reason, "none")
        mapping, reason = heavy_atom_mapping(molecule, type_record)
        if mapping is None:
            return Conformers(None, 0, reason, "none")
        coordinates, force_field = self.embed(molecule)
        if coordinates is None:
            return Conformers(None, 0, force_field, "none")
        selected = self.select(coordinates)
        row = {position: k for k, position in enumerate(heavy)}
        order = np.asarray([row[int(p)] for p in mapping], np.int64)  # RDKit heavy atom -> canonical heavy row
        out = np.zeros((len(selected), len(heavy), 3), np.float32)  # [C, n_heavy, 3]
        for c, k in enumerate(selected):
            out[c, order] = coordinates[k]
        return Conformers(out, len(selected), "ok", force_field)

    def embed(self, molecule: Chem.Mol) -> tuple[np.ndarray | None, str]:
        """(centred heavy-atom coordinates [C, n_heavy, 3] in RDKit order, force field) or (None, 'embed_failed')."""
        with_hydrogens = Chem.AddHs(molecule)
        parameters = AllChem.ETKDGv3()
        parameters.randomSeed = self.seed
        parameters.pruneRmsThresh = self.embedding_prune_rmsd
        parameters.useRandomCoords = True
        parameters.timeout = self.embedding_timeout
        conformer_ids = list(AllChem.EmbedMultipleConfs(with_hydrogens, numConfs=self.n_embedded, params=parameters))
        if not conformer_ids:
            return None, "embed_failed"
        try:
            if AllChem.MMFFHasAllMoleculeParams(with_hydrogens):
                AllChem.MMFFOptimizeMoleculeConfs(with_hydrogens, maxIters=self.optimisation_iterations)
                force_field = "mmff"
            else:
                AllChem.UFFOptimizeMoleculeConfs(with_hydrogens, maxIters=self.optimisation_iterations)
                force_field = "uff"
        except Exception:  # noqa: BLE001
            force_field = "none"
        heavy = [atom.GetIdx() for atom in with_hydrogens.GetAtoms() if atom.GetAtomicNum() != HYDROGEN]
        coordinates = np.stack(
            [np.asarray(with_hydrogens.GetConformer(c).GetPositions(), np.float64)[heavy] for c in conformer_ids]
        )  # [C, n_heavy, 3]
        coordinates -= coordinates.mean(1, keepdims=True)
        return coordinates, force_field

    def select(self, coordinates: np.ndarray) -> list[int]:
        """Drop near-duplicates (RMSD < kept_min_rmsd to an earlier kept one), then keep at most max_kept by max-min
        diversity starting from the first embedded conformer."""
        kept = []
        for k in range(len(coordinates)):
            if all(self.rmsd(coordinates[k], coordinates[j]) >= self.kept_min_rmsd for j in kept):
                kept.append(k)
        if len(kept) <= self.max_kept:
            return kept
        chosen = [kept[0]]
        while len(chosen) < self.max_kept:
            remaining = [j for j in kept if j not in chosen]
            chosen.append(max(remaining, key=lambda j: min(self.rmsd(coordinates[j], coordinates[c]) for c in chosen)))
        return chosen

    @staticmethod
    def rmsd(first: np.ndarray, second: np.ndarray) -> float:
        """Kabsch RMSD of two centred point sets [n, 3] with the same order."""
        return kabsch(first, second)[1]
