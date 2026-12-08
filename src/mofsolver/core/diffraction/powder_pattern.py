# powder_pattern.py
"""Powder pattern of a structure in a fixed cell, differentiable in the positions (thesis, app. Pattern Simulation)."""

import math

import numpy as np
import torch

from .reflections import ReflectionList

CU_K_ALPHA = 1.54184  # A, the wavelength of pymatgen's 'CuKa'
TWO_THETA_RANGE, TWO_THETA_STEP = (3.0, 30.0), 0.02  # degrees: the grid of the dataset patterns
FWHM, LORENTZIAN_FRACTION = 0.1559, 0.727  # degrees; pseudo-Voigt peak shape
WINDOW_PADDING = 1.0  # degrees: reflections this far outside the grid still contribute their tails
FORM_FACTOR_SCALE = 41.78214  # the constant of pymatgen's analytic atomic form factor


def _scattering_parameters() -> dict[int, np.ndarray]:
    from pymatgen.analysis.diffraction.xrd import ATOMIC_SCATTERING_PARAMS
    from pymatgen.core.periodic_table import Element

    return {Element(symbol).Z: np.asarray(values, float) for symbol, values in ATOMIC_SCATTERING_PARAMS.items()}


class PowderPattern:
    """Simulated profile y(x) of fixed elements in a fixed cell, as a function of the fractional positions x [N, 3]:

        F_hkl = sum_n f_n(s) exp(2 pi i hkl . x_n),  s = |g| / 2,  f_n(s) = Z_n - 41.78214 s^2 sum_k a_nk exp(-b_nk s^2)
        I_hkl = 2 LP(theta) |F_hkl|^2,  LP(theta) = (1 + cos^2 2theta) / (sin^2 theta cos theta)
        y(2theta) = sum_hkl P(2theta - 2theta_hkl) I_hkl,  P = eta Lorentzian + (1 - eta) Gaussian, both of height 1
        y <- (y - min y) / max y

    With the cell fixed, everything but the phases is precomputed, so that a call costs two matrix products.
    Defaults are those of the dataset patterns: Cu K-alpha, 3-30 degrees in steps of 0.02.
    """

    _parameters: dict[int, np.ndarray] | None = None

    def __init__(
        self,
        atomic_numbers: np.ndarray,
        lattice: np.ndarray,
        device: str = "cpu",
        dtype: torch.dtype = torch.float64,
        fwhm: float = FWHM,
        wavelength: float = CU_K_ALPHA,
        two_theta_range: tuple[float, float] = TWO_THETA_RANGE,
        step: float = TWO_THETA_STEP,
    ) -> None:
        PowderPattern._parameters = PowderPattern._parameters or _scattering_parameters()
        atomic_numbers = np.asarray(atomic_numbers, int)  # [N]
        lattice = np.asarray(lattice, float)  # [3, 3]
        assert atomic_numbers.ndim == 1 and lattice.shape == (3, 3)
        grid = np.arange(two_theta_range[0], two_theta_range[1] + 1e-9, step)  # [G]
        window = (two_theta_range[0] - WINDOW_PADDING, two_theta_range[1] + WINDOW_PADDING)
        reflections = ReflectionList(lattice, window, wavelength)
        theta = np.arcsin(np.clip(wavelength * reflections.g / 2, -1, 1))  # [M]
        s_squared = (reflections.g / 2) ** 2  # [M]
        lorentz_polarisation = (1 + np.cos(2 * theta) ** 2) / (np.sin(theta) ** 2 * np.cos(theta))  # [M]
        form_factor_of = {element: self._form_factor(element, s_squared) for element in np.unique(atomic_numbers)}
        form_factors = np.stack([form_factor_of[element] for element in atomic_numbers], 1)  # [M, N]
        peaks = self._peak_matrix(np.degrees(2 * theta), grid, fwhm)  # [G, M]
        tensor = lambda array: torch.as_tensor(array, dtype=dtype, device=device)  # noqa: E731
        self.hkl = tensor(reflections.hkl)  # [M, 3]
        self.form_factors = tensor(form_factors)  # [M, N]
        self.weights = tensor(2 * lorentz_polarisation)  # [M]
        self.peaks = tensor(peaks)  # [G, M]
        self.inverse_lattice = tensor(np.linalg.inv(lattice))  # [3, 3]
        self.n_reflections = len(reflections)
        self.device = device

    def profile(self, fractional: torch.Tensor) -> torch.Tensor:
        assert fractional.shape == (self.form_factors.shape[1], 3)
        phases = 2 * math.pi * (self.hkl @ fractional.T)  # [M, N]
        real = (self.form_factors * torch.cos(phases)).sum(1)  # [M]
        imaginary = (self.form_factors * torch.sin(phases)).sum(1)  # [M]
        profile = self.peaks @ (self.weights * (real * real + imaginary * imaginary))  # [G]
        assert profile.shape == (self.peaks.shape[0],)
        return (profile - profile.min()) / profile.max()

    def profile_cartesian(self, positions: torch.Tensor) -> torch.Tensor:
        assert positions.shape == (self.form_factors.shape[1], 3)
        return self.profile(positions @ self.inverse_lattice)  # [G]

    @classmethod
    def _form_factor(cls, element: int, s_squared: np.ndarray) -> np.ndarray:
        parameters = cls._parameters[element]  # [K, 2]: a_k, b_k
        return element - FORM_FACTOR_SCALE * s_squared * (
            parameters[:, 0] * np.exp(-parameters[:, 1] * s_squared[:, None])
        ).sum(1)

    @staticmethod
    def _peak_matrix(
        two_theta: np.ndarray, grid: np.ndarray, fwhm: float, eta: float = LORENTZIAN_FRACTION
    ) -> np.ndarray:
        """P[g, m] = eta gamma^2 / (d^2 + gamma^2) + (1 - eta) exp(-d^2 / 2 sigma^2),
        with d = grid_g - 2theta_m, gamma = FWHM / 2 and sigma = FWHM / (2 sqrt(2 ln 2))."""
        offset = grid[:, None] - two_theta[None, :]  # [G, M]
        sigma = fwhm / (2 * math.sqrt(2 * math.log(2)))
        gamma = fwhm / 2
        return eta * gamma**2 / (offset**2 + gamma**2) + (1 - eta) * np.exp(-0.5 * (offset / sigma) ** 2)
