# target_selection.py
"""Whether an hMOF-100 test structure can be a benchmark target: its deposited structure is valid, the coarse
representation accepts it, and every linker type is a molecule."""

from mofsolver.core.representation.coarse.roles import ROLE_BLOCK
from mofsolver.evaluation.benchmark.benchmark_dataset import BenchmarkDataset

from .validity import Validity

NOT_A_MOLECULE = {"smiles_unsanitisable", "skeleton_mismatch"}


def deposited_is_valid(target: int) -> tuple[int, bool]:
    reference = BenchmarkDataset("hmof").reference("test", target)
    score = Validity().score(reference.atomic_numbers, reference.lattice, reference.fractional)
    return target, bool(Validity.verdict(score, score)["valid"])


def rejection(target: int, rows: dict, status: dict) -> str | None:
    """Why a target with a valid deposited structure is not kept (None: it is kept)."""
    row = rows.get(target)
    if row is None:  # rejected by the coarse representation
        return "infinite_organic_network"
    blocks = [row["block_id"][u] for u in range(len(row["z"])) if row["role"][u] == ROLE_BLOCK]
    return "linker_not_a_molecule" if any(status.get(block) in NOT_A_MOLECULE for block in blocks) else None
