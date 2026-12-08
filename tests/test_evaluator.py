# test_evaluator.py
"""Small checks of the evaluator on a structure made here (a zinc-oxygen-carbon toy, no dataset needed)."""
import numpy as np

from mofsolver.core.diffraction.powder_pattern import PowderPattern
from mofsolver.evaluation.benchmark.candidate_structure import CandidateStructure
from mofsolver.evaluation.metrics.lattice.lattice_criteria import LatticeCriteria


def test_left_handed_cell_is_the_same_crystal() -> None:
    lat = np.array([[6.0, 0, 0], [0.5, 7.0, 0], [0.3, 0.2, 8.0]])
    frac = np.array([[0.1, 0.2, 0.3], [0.4, 0.1, 0.7]])
    left = lat.copy()
    left[2] *= -1
    f2 = frac.copy()
    f2[:, 2] = -f2[:, 2]
    right_lat, right_frac = CandidateStructure([6, 8], left, f2).right_handed()
    assert np.allclose(right_lat, lat) and np.allclose(right_frac, frac)


def test_pattern_is_invariant_under_translation() -> None:
    import torch

    lat = np.diag([8.0, 9.0, 10.0])
    z = [30, 8, 6]
    frac = np.array([[0.1, 0.2, 0.3], [0.3, 0.2, 0.3], [0.4, 0.4, 0.3]])
    op = PowderPattern(z, lat)
    a = op.profile(torch.as_tensor(frac))
    b = op.profile(torch.as_tensor((frac + 0.37) % 1.0))
    assert torch.allclose(a, b, atol=1e-9) and len(a) == 1351


def test_lattice_criterion_is_independent_of_the_setting() -> None:
    lat = np.array([[6.0, 0, 0], [0.5, 7.0, 0], [0.3, 0.2, 8.0]])
    transform = np.array([[1, 1, 0], [0, 1, 0], [0, 1, 1]])
    assert LatticeCriteria.metrics(transform @ lat, lat, lat, 1)["lat_ok"]
    assert not LatticeCriteria.metrics(1.05 * lat, lat, lat, 1)["lat_ok"]
