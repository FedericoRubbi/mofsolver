# elements.py
"""Classification of the chemical elements and chemical formulas."""

from collections import Counter
from collections.abc import Iterable

import numpy as np
from ase.data import chemical_symbols

HYDROGEN, CARBON, OXYGEN = 1, 6, 8
HALOGENS = frozenset({9, 17, 35, 53, 85})  # F, Cl, Br, I, At
MONOVALENT = frozenset({1, 9, 17, 35, 53})  # H, F, Cl, Br, I

# The complement of the metal set of mofstructure.is_metal, listed explicitly to avoid the side effects of importing it.
# The metalloids Si, Ge, As, Sb and Te are non-metals.
NON_METALS = frozenset("H He B C N O F Ne Si P S Cl Ar Ge As Se Br Kr Sb Te I Xe At Rn Og".split())


def is_metal(atomic_number: int) -> bool:
    return chemical_symbols[int(atomic_number)] not in NON_METALS


def metal_mask(atomic_numbers: Iterable[int]) -> np.ndarray:
    return np.array([is_metal(number) for number in atomic_numbers], dtype=bool)  # [N]


METAL_NUMBERS = np.array([number for number in range(1, 100) if is_metal(number)], dtype=np.int64)  # [M]


def chemical_formula(atomic_numbers: Iterable[int]) -> str:
    """Elements by decreasing count, ties in alphabetical order: 'C8H4O4Zn2'."""
    counts = Counter(int(number) for number in atomic_numbers)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], chemical_symbols[item[0]]))
    return "".join(f"{chemical_symbols[number]}{count}" for number, count in ordered)
