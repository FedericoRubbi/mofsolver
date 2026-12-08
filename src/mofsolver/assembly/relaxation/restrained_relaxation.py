# restrained_relaxation.py
"""Restrained relaxation (thesis, Section 'Restrained Relaxation'): uMOF-MH in the fixed cell with FIRE plus the
connectivity restraint, then optionally a free stage without it. Runs in the environment with mace-torch.

An item is {id, z, metal, lattice, frac, restraints [[i, j, "stiff"|"soft", multiplicity]], bonded [[i, j]],
restraint (constants), relax_cell (optional)}."""

import time

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.mixing import SumCalculator
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

from mofsolver import paths

from .connectivity_restraint import ConnectivityRestraint

POTENTIALS = ("umof-mh", "mace-mp-0")


class RestrainedRelaxation:
    def __init__(self, calculator: Calculator, steps: int, free_steps: int, fmax: float) -> None:
        self.calculator, self.steps, self.free_steps, self.fmax = calculator, steps, free_steps, fmax

    @staticmethod
    def potential(name: str, model: str, dtype: str) -> Calculator:
        """uMOF-MH (arXiv 2608.28100), or a MACE-MP-0 model."""
        if name == "umof-mh":
            from mace.calculators import MACECalculator

            return MACECalculator(model_paths=str(paths.UMOF_MH), device="cuda", default_dtype=dtype, head="r2scan+d4")
        from mace.calculators import mace_mp

        return mace_mp(model=model, device="cuda", default_dtype=dtype)

    @staticmethod
    def optimise(atoms: Atoms, relax_cell: bool, fmax: float, steps: int) -> int:
        optimiser = FIRE(FrechetCellFilter(atoms) if relax_cell else atoms, logfile=None)
        optimiser.run(fmax=fmax, steps=steps)
        return int(optimiser.nsteps)

    @staticmethod
    def stage(atoms: Atoms, steps: int) -> dict:
        return {
            "lattice": atoms.cell.array.tolist(),
            "frac": atoms.get_scaled_positions(wrap=False).tolist(),
            "energy_per_atom": float(atoms.get_potential_energy() / len(atoms)),
            "steps": steps,
        }

    def relax(self, item: dict) -> dict:
        """{id, restrained: {lattice, frac, energy_per_atom, steps}, free: {..., fmax}, seconds} or {id, error,
        seconds}."""
        out = {"id": item["id"]}
        if not np.isfinite(np.asarray(item["frac"], float)).all():  # NaN coordinates make each MACE call ~1000x slower
            return out | {"error": "nonfinite_input", "seconds": 0.0}
        atoms = Atoms(
            numbers=item["z"], scaled_positions=np.asarray(item["frac"]) % 1.0, cell=item["lattice"], pbc=True
        )
        started, constants = time.time(), item.get("restraint", {})  # per-item K_soft, K_stiff, k_rep
        stiffness = {kind: constants[f"K_{kind}"] for kind in ("soft", "stiff") if f"K_{kind}" in constants}
        restraint = ConnectivityRestraint(
            item["z"],
            item["metal"],
            item.get("restraints", []),
            bonded=item.get("bonded", []),
            k_rep=constants.get("k_rep", 5.0),
            K_override=stiffness,
        )
        atoms.calc = SumCalculator([self.calculator, restraint])
        try:
            out["restrained"] = self.stage(atoms, self.optimise(atoms, item.get("relax_cell"), self.fmax, self.steps))
            atoms.calc = self.calculator
            out["free"] = self.stage(atoms, self.optimise(atoms, item.get("relax_cell"), self.fmax, self.free_steps))
            out["free"]["fmax"] = float(np.abs(atoms.get_forces()).max())
        except Exception as error:  # noqa: BLE001  (the error is the result of the item)
            message = f"{type(error).__name__}: {error}"
            out["error"] = message[:200] + (" ... " + message[-300:] if len(message) > 500 else message[200:500])
        out["seconds"] = round(time.time() - started, 2)
        return out
