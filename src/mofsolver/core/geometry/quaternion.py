# quaternion.py
"""Rotations from unit quaternions q = (w, x, y, z) (torch, batched) and back (NumPy, one matrix)."""

import math

import numpy as np
import torch


def quaternion_to_rotation(quaternion: torch.Tensor) -> torch.Tensor:
    """[..., 4] -> [..., 3, 3]; the quaternion is normalised first."""
    assert quaternion.shape[-1] == 4
    q = quaternion / quaternion.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w, x, y, z = q.unbind(-1)
    entries = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return torch.stack(entries, -1).reshape(*q.shape[:-1], 3, 3)  # [..., 3, 3]


def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """[3, 3] -> [4], from the largest of the trace and the diagonal entries (numerically stable branch)."""
    assert rotation.shape == (3, 3)
    m = rotation
    trace = np.trace(m)
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    axis = int(np.argmax(np.diag(m)))
    if axis == 0:
        s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if axis == 1:
        s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
