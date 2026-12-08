# refinement_objective.py
"""Objective of the geometric refinement (thesis, Equation refine) for S starts at once: supplied bonds within their
windows on the nearest `multiplicity` images and beyond the separation on the others, the floors of pairs two bonds
apart, the repulsion of the other cross-body pairs (weight ramped by the caller) and the quaternion norms."""

import itertools

import torch

from mofsolver.core.geometry.quaternion import quaternion_to_rotation

from .placement_problem import PlacementProblem

IMAGES = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3)), dtype=torch.float32)  # [27, 3]
QUATERNION_WEIGHT = 0.1


def as_tensor(values: object, device: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(values, device=device, dtype=dtype)


class RefinementObjective:
    def __init__(self, problem: PlacementProblem, lattice: torch.Tensor, bodies: torch.Tensor) -> None:
        """lattice [3, 3] float32; bodies [S, blocks, heavy, 3] centred conformer coordinates (Cartesian)."""
        assert lattice.shape == (3, 3) and bodies.ndim == 4
        device, pos = lattice.device, problem.pos
        self.lattice, self.inverse, self.bodies = lattice, torch.linalg.inv(lattice), bodies
        sources = [self.core_source(problem, atom) for atom in problem.core]
        kind = as_tensor([source[0] for source in sources], device, torch.long)
        self.slot = as_tensor([source[1] for source in sources], device, torch.long)
        self.rank = as_tensor([source[2] for source in sources], device, torch.long)
        self.explicit_atoms, self.linker_atoms = (
            torch.nonzero(kind == 0).squeeze(-1),
            torch.nonzero(kind == 1).squeeze(-1),
        )
        self.bond_i = as_tensor([pos[i] for i, _, _ in problem.bonds], device, torch.long)
        self.bond_j = as_tensor([pos[j] for _, j, _ in problem.bonds], device, torch.long)
        self.multiplicity = as_tensor([mu for _, _, mu in problem.bonds], device, torch.long)
        self.bond_sep, self.bond_lo = as_tensor(problem.bond_sep, device), as_tensor(problem.bond_lo, device)
        self.bond_hi = as_tensor(problem.bond_hi, device)
        self.floor_i = as_tensor([pos[i] for i, _ in problem.d13], device, torch.long)
        self.floor_j = as_tensor([pos[j] for _, j in problem.d13], device, torch.long)
        self.floor = as_tensor(problem.d13_floor, device)
        self.repel_i, self.repel_j = (
            as_tensor(problem.rep_i, device, torch.long),
            as_tensor(problem.rep_j, device, torch.long),
        )
        self.repel_distance = as_tensor(problem.rep_r, device)
        self.images = IMAGES.to(device)

    @staticmethod
    def core_source(problem: PlacementProblem, atom: int) -> tuple[int, int, int]:
        """(0, explicit index, 0) for an explicit atom, (1, block index, heavy rank) for a linker atom."""
        u = problem.body[atom]
        if u in problem.explicit:
            return 0, problem.explicit.index(u), 0
        return 1, problem.blocks.index(u), problem.heavy[u].index(atom - problem.offset[u])

    def core_fractional(self, explicit: torch.Tensor, centres: torch.Tensor, quaternions: torch.Tensor) -> torch.Tensor:
        """explicit [S, ne, 3], centres [S, nb, 3] fractional, quaternions [S, nb, 4] -> core [S, n_core, 3]."""
        out = torch.zeros((len(explicit), len(self.slot), 3), device=explicit.device)
        if len(self.explicit_atoms):
            out[:, self.explicit_atoms] = explicit[:, self.slot[self.explicit_atoms]]
        if len(self.linker_atoms):
            rotated = torch.einsum("sbij,sbhj->sbhi", quaternion_to_rotation(quaternions), self.bodies)
            linkers = rotated @ self.inverse + centres[:, :, None, :]  # [S, nb, heavy, 3] fractional
            out[:, self.linker_atoms] = linkers[:, self.slot[self.linker_atoms], self.rank[self.linker_atoms]]
        return out

    def distances(self, fractional: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """[S, P, 27]: the distances of the pairs to the 27 images around the minimum image."""
        delta = fractional[:, second] - fractional[:, first]
        delta = delta - torch.round(delta)  # [S, P, 3]
        return ((delta[:, :, None, :] + self.images) @ self.lattice).norm(dim=-1)

    def __call__(self, variables: tuple, repulsion_weight: float) -> tuple[torch.Tensor, dict]:
        """variables (explicit, centres, quaternions) -> (total [S], terms {bond, angle, clash, quat} [S])."""
        fractional, quaternions = self.core_fractional(*variables), variables[2]
        starts = len(fractional)
        zero = torch.zeros(starts, device=fractional.device)
        relu = torch.relu
        terms = {"bond": zero}
        if len(self.bond_i):
            nearest = self.distances(fractional, self.bond_i, self.bond_j).sort(-1).values  # nearest images first
            bonded = torch.arange(27, device=fractional.device)[None, None, :] < self.multiplicity[None, :, None]
            violation = relu(self.bond_lo[None, :, None] - nearest) + relu(nearest - self.bond_hi[None, :, None])
            within = (violation**2 * bonded).sum(
                (1, 2)
            )  # created before the other term: the order of the gradient sums
            terms["bond"] = within + (relu(self.bond_sep[None, :, None] - nearest) ** 2 * ~bonded).sum((1, 2))
        if len(self.floor_i):
            closest = self.distances(fractional, self.floor_i, self.floor_j).min(-1).values
            terms["angle"] = (relu(self.floor[None] - closest) ** 2).sum(1)
        else:
            terms["angle"] = zero
        if len(self.repel_i):
            terms["clash"] = (
                relu(self.repel_distance[None, :, None] - self.distances(fractional, self.repel_i, self.repel_j)) ** 2
            ).sum((1, 2))
        else:
            terms["clash"] = zero
        terms["quat"] = ((quaternions.norm(dim=-1) - 1) ** 2).sum(1) if quaternions.shape[1] else zero
        total = terms["bond"] + terms["angle"] + repulsion_weight * terms["clash"] + QUATERNION_WEIGHT * terms["quat"]
        return total, terms
