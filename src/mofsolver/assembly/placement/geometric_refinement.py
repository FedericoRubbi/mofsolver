# geometric_refinement.py
"""Geometric refinement (thesis, Equation refine): rigid linkers (centre and quaternion), free metals and explicit
atoms, all starts in parallel, Adam on the objective with the repulsion ramped in over the first half."""

import numpy as np
import torch

from .placement_problem import PlacementProblem
from .refinement_objective import RefinementObjective


def random_conformers(problem: PlacementProblem, starts: int, seed: int) -> np.ndarray:
    """[S, blocks]: conformer of every block, drawn per block and start."""
    if not problem.blocks:
        return np.zeros((starts, 0), int)
    draws = [
        np.random.default_rng(seed + s).integers(0, max(1, problem.n_conf[u]), size=1)[0]
        for u in problem.blocks
        for s in range(starts)
    ]
    return np.stack(draws).reshape(len(problem.blocks), starts).T


def body_coordinates(problem: PlacementProblem, conformers: np.ndarray) -> np.ndarray:
    """[S, blocks, heavy, 3] float32: the centred conformer of every block and start, zero-padded."""
    heavy = max([len(problem.heavy[u]) for u in problem.blocks] + [1])
    bodies = np.zeros((len(conformers), len(problem.blocks), heavy, 3), np.float32)
    for s, choice in enumerate(conformers):
        for b, u in enumerate(problem.blocks):
            coordinates = problem.conformer(u, int(choice[b]))
            bodies[s, b, : len(coordinates)] = coordinates
    return bodies


def place(
    problem: PlacementProblem,
    lattice: np.ndarray,
    starts: int = 64,
    steps: int = 1500,
    lr: float = 0.02,
    seed: int = 0,
    device: str = "cuda",
    init: dict | None = None,
    conf_choice: np.ndarray | None = None,
) -> dict:
    """Optimise S starts from random poses, or from init (explicit [S, ne, 3], centre [S, nb, 3], quat [S, nb, 4]).
    -> core_frac [S, n_core, 3], loss [S], terms {name: [S]}, conf [S, nb], evals."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cell = torch.tensor(np.asarray(lattice, np.float64), dtype=torch.float32, device=device)
    explicit, blocks = len(problem.explicit), len(problem.blocks)
    conformers = random_conformers(problem, starts, seed) if conf_choice is None else conf_choice
    bodies = torch.tensor(body_coordinates(problem, conformers), device=device)
    if init is None:
        variables = (
            torch.rand((starts, explicit, 3), generator=generator),
            torch.rand((starts, blocks, 3), generator=generator),
            torch.randn((starts, blocks, 4), generator=generator),
        )
    else:
        variables = tuple(
            torch.tensor(np.asarray(init[key]), dtype=torch.float32) for key in ("explicit", "centre", "quat")
        )
    variables = tuple(value.to(device).requires_grad_(True) for value in variables)
    objective = RefinementObjective(problem, cell, bodies)
    optimiser = torch.optim.Adam(variables, lr=lr)
    for step in range(steps):
        total, _ = objective(variables, min(1.0, 0.02 + 2 * step / steps))
        optimiser.zero_grad()
        total.sum().backward()
        optimiser.step()
    with torch.no_grad():
        total, terms = objective(variables, 1.0)
        core = objective.core_fractional(*variables)
    return {
        "core_frac": core.cpu().numpy(),
        "loss": total.cpu().numpy(),
        "terms": {name: value.cpu().numpy() for name, value in terms.items()},
        "conf": conformers,
        "evals": steps * starts,
    }
