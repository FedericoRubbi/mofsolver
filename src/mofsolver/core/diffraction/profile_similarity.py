# profile_similarity.py
"""Normalisation and comparison of powder profiles."""

import numpy as np
import torch

Profile = np.ndarray | torch.Tensor


def normalise(profile: Profile) -> Profile:
    """(y - min y) / max y, as the dataset loader."""
    assert profile.ndim == 1
    return (profile - profile.min()) / profile.max()


def cosine(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """cos = a.b / (|a| |b|); the weighted profile residual with the least-squares scale is Rwp = sqrt(1 - cos^2)."""
    assert first.ndim == 1 and first.shape == second.shape
    return (first @ second) / (first.norm() * second.norm() + 1e-12)
