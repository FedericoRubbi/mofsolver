# test_cases.py
"""The test cases of Xrd2MOF: the metal, the linkers and their proportion and the oxidation state of a target, as its
test_cases.csv (one linker) and test_cases_dual.csv (two) read them; targets with several metal elements, other
numbers of linkers or linker SMILES that RDKit cannot read are unsupported."""

import math

from ase.data import chemical_symbols
from rdkit import Chem

from .hmof_linkers import HmofLinkers

NON_METALS = {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 51, 52, 53, 54, 85, 86}
HMOF_OXIDATION = {"Zn": 2, "Cu": 2, "V": 4}
HEADER = ["Materials_name", "Metal_nodes", "Organic_linkers", "Linker_proportion", "Metal_valence", "Linker_valence"]


class TestCases:
    @staticmethod
    def composition(dataset: str, record: dict, target: int, hmof: HmofLinkers | None) -> tuple[list, list, int | None]:
        """(metal symbols, [(linker smiles, count)], oxidation state of the single metal or None)."""
        if dataset == "fairmof":
            metals = list(record["metals"])
            linkers = [(linker["smiles"], int(linker["count"])) for linker in record["linkers"]]
            state = int(round(record["oxidation_states"].get(metals[0], 2))) if len(metals) == 1 else None
            return metals, linkers, state
        metals = sorted({chemical_symbols[int(z)] for z in record["atom_type"] if int(z) not in NON_METALS})
        state = HMOF_OXIDATION.get(metals[0]) if len(metals) == 1 else None
        return metals, hmof.linkers(target) or [], state

    @staticmethod
    def unsupported(metals: list, linkers: list) -> str | None:
        if len(metals) != 1:
            return f"{len(metals)} metal elements"
        if not 1 <= len(linkers) <= 2:
            return f"{len(linkers)} linkers"
        if any(Chem.MolFromSmiles(smiles) is None for smiles, _ in linkers):  # organic_linkers.py of Xrd2MOF reads them
            return "linker SMILES not readable by RDKit"
        return None

    @staticmethod
    def case_row(name: str, metal: str, linkers: list, state: int | None) -> list:
        """The row of test_cases.csv (one linker) or test_cases_dual.csv (two: proportions reduced by their gcd)."""
        smiles = str([smiles for smiles, _ in linkers])
        if len(linkers) == 1:
            return [name, metal, smiles, "", state, ""]
        counts = [max(1, count) for _, count in linkers]
        divisor = math.gcd(*counts)
        return [name, metal, smiles, ",".join(str(count // divisor) for count in counts), state, ""]
