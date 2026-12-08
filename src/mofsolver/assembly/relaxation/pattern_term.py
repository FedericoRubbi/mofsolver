# pattern_term.py
"""ASE calculator of the pattern term of the refinement against the pattern: E = weight N Rwp^2 with Rwp^2 = 1 - cos^2
between the simulated and the target profile, and its forces, in the fixed cell."""

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes

from mofsolver.core.diffraction.powder_pattern import PowderPattern
from mofsolver.core.diffraction.profile_similarity import cosine, normalise


class PXRDBias(Calculator):
    implemented_properties = ["energy", "forces", "stress", "free_energy"]

    def __init__(
        self, z: np.ndarray, lattice: np.ndarray, y_target: np.ndarray, lam: float, device: str = "cpu"
    ) -> None:
        super().__init__()
        self.op, self.lam = PowderPattern(z, lattice, device=device), float(lam)
        target = normalise(np.asarray(y_target, float))
        self.yt = torch.as_tensor(target, dtype=torch.float64, device=device)
        self.last = {}

    def calculate(
        self, atoms: object = None, properties: tuple = ("energy",), system_changes: list = all_changes
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        positions = torch.tensor(atoms.get_positions(), dtype=torch.float64, device=self.op.device, requires_grad=True)
        similarity = cosine(self.op.profile_cartesian(positions), self.yt)
        squared = 1 - similarity * similarity  # Rwp^2
        energy = self.lam * len(atoms) * squared
        energy.backward()
        self.last = {"cos": float(similarity), "rwp": float(squared.clamp_min(0).sqrt())}
        forces = -positions.grad.cpu().numpy()
        self.results = {"energy": float(energy), "free_energy": float(energy), "forces": forces, "stress": np.zeros(6)}
