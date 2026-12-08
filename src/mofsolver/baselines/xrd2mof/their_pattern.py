# their_pattern.py
"""The input pattern of Xrd2MOF by its own recipe: pymatgen reflections of 5-110 degrees moved to the nearest of 5,250
steps, Gaussians of the Scherrer width for a crystallite size drawn from 1-100, uniform noise, scaled to 0-100."""

import math
import random

import numpy as np
from pymatgen.analysis.diffraction import xrd
from pymatgen.core import Structure

STEPS = np.linspace(5.0, 110, 5250)
SIZES = np.linspace(1, 100)
NOISE = np.linspace(-0.75, 0.75, 1000)
CU_WAVELENGTH, SHAPE, FWHM_TO_SIGMA = 0.15406, 0.9, 2.35482


def their_pattern(structure: Structure, seed: int) -> np.ndarray:
    """[5250] in [0, 100]; the draws of Python's random module seeded with `seed`."""
    random.seed(seed)
    reflections = xrd.XRDCalculator().get_pattern(structure, two_theta_range=(5.0, 110))
    size = random.choice(SIZES)
    sticks = np.zeros(len(STEPS))
    for angle, height in zip(reflections.x, reflections.y, strict=True):
        sticks[np.argmin(np.abs(angle - STEPS))] = height
    total = np.zeros(len(STEPS))
    for angle, height in zip(STEPS, sticks, strict=True):
        if height != 0:
            width = (SHAPE / CU_WAVELENGTH) * (math.cos(math.radians(angle / 2.0)) / size)  # Scherrer
            total += height * np.exp(-((STEPS - angle) ** 2) / (width / FWHM_TO_SIGMA))
    noisy = total + np.array([random.choice(NOISE) for _ in STEPS])
    noisy = noisy - noisy.min()
    return 100 * noisy / noisy.max()
