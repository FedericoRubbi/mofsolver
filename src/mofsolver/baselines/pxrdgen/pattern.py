# pattern.py
"""The input pattern of PXRDGen and its dataset entry. The released container holds no preprocessing: the pattern is
computed according to its specification and agrees with the sample patterns it contains (pymatgen Cu Ka1 reflections,
5-80 degrees in steps of 0.01, Lorentzian width 0.08 degrees, maximum normalised); structures are Niggli reduced."""

import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Lattice, Structure

TWO_THETA = np.round(np.arange(5.0, 80.0 + 1e-9, 0.01), 2)  # 7,501 points
FWHM = 0.08
CHUNK = 512  # reflections per step of the Lorentzian sum


def pattern(structure: Structure) -> np.ndarray:
    """Sum of Lorentzians h * w^2 / ((2theta - x)^2 + w^2), w = FWHM / 2, on TWO_THETA, maximum 1  [7501] float32."""
    reflections = XRDCalculator(wavelength="CuKa1").get_pattern(structure, two_theta_range=(4.0, 81.0))
    positions, heights = np.asarray(reflections.x), np.asarray(reflections.y)  # [R]
    half_width, out = FWHM / 2, np.zeros(TWO_THETA.size)
    for first in range(0, len(positions), CHUNK):
        offset = TWO_THETA[None, :] - positions[first : first + CHUNK, None]  # [chunk, 7501]
        out += (heights[first : first + CHUNK, None] * half_width**2 / (offset**2 + half_width**2)).sum(0)  # [7501]
    return (out / out.max()).astype(np.float32)


def dataset_entry(item: tuple) -> dict:
    """(z [N], lattice [3, 3], fractional [N, 3]) -> {graph_arrays: (frac, z, lengths, angles, N), xrd_array}."""
    z, lattice, fractional = item
    structure = Structure(Lattice(lattice), [int(v) for v in z], np.asarray(fractional) % 1.0)
    structure = structure.get_reduced_structure()
    graph = (
        structure.frac_coords.astype(np.float32),
        np.array([species.Z for species in structure.species], np.int64),
        np.array(structure.lattice.abc, np.float32),
        np.array(structure.lattice.angles, np.float32),
        len(structure),
    )
    return {"graph_arrays": graph, "xrd_array": pattern(structure)}
