# oracle_start.py
"""Starts of the geometric refinement at the reference placement plus noise (ablation): the explicit atoms at their
reference positions, every linker as its best-fitting conformer (lowest Kabsch RMSD to the in-crystal heavy atoms)
in the in-crystal pose."""

import numpy as np

from mofsolver.core.geometry.kabsch import kabsch
from mofsolver.core.geometry.quaternion import rotation_to_quaternion
from mofsolver.core.representation.decoration.deposited_reference import DepositedReference

from .placement_problem import PlacementProblem


def best_pose(problem: PlacementProblem, u: int, heavy: np.ndarray) -> tuple[int, np.ndarray]:
    """(conformer, rotation) of block u closest to its heavy atoms [h, 3] (Cartesian, centred)."""
    best = None
    for conformer in range(problem.n_conf[u]):
        rotation, rmsd = kabsch(problem.conformer(u, conformer), heavy)
        if best is None or rmsd < best[0]:
            best = (rmsd, conformer, rotation)
    return best[1], best[2]


def oracle_init(
    problem: PlacementProblem,
    reference: DepositedReference,
    lattice: np.ndarray,
    starts: int,
    noise_A: float = 0.2,  # noqa: N803
    noise_rad: float = 0.1,
    seed: int = 0,
) -> tuple[dict, np.ndarray]:
    """(start of geometric_refinement.place with Gaussian noise of noise_A angstrom on the positions and noise_rad / 2
    on the quaternion components, conformers [S, nb])."""
    rng, cell = np.random.default_rng(seed), np.asarray(lattice, float)
    inverse, positions = np.linalg.inv(cell), np.asarray(reference.positions)
    explicit = (
        np.stack([positions[problem.offset[u]] for u in problem.explicit]) if problem.explicit else np.zeros((0, 3))
    )
    centres, quaternions, conformers = [], [], []
    for u in problem.blocks:
        heavy = positions[[problem.offset[u] + p for p in problem.heavy[u]]] @ cell
        centre = heavy.mean(0)
        conformer, rotation = best_pose(problem, u, heavy - centre)
        centres.append(centre @ inverse)
        quaternions.append(rotation_to_quaternion(rotation))
        conformers.append(conformer)
    centres, quaternions = np.asarray(centres).reshape(-1, 3), np.asarray(quaternions).reshape(-1, 4)
    conformers = np.asarray(conformers, int)
    init = {
        "explicit": np.repeat(explicit[None], starts, 0) + rng.normal(0, noise_A, (starts, *explicit.shape)) @ inverse,
        "centre": np.repeat(centres[None], starts, 0) + rng.normal(0, noise_A, (starts, len(centres), 3)) @ inverse,
        "quat": np.repeat(quaternions[None], starts, 0) + rng.normal(0, noise_rad / 2, (starts, len(quaternions), 4)),
    }
    return init, np.repeat(conformers[None], starts, 0)
