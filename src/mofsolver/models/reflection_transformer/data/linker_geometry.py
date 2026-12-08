# linker_geometry.py
"""Atoms of the linkers of a batch of structures, packed segment by segment: one conformer per (structure, linker)
slot, each centred on its own centroid. In training the `stochastic` geometry draws a random conformer, rotates every
usable torsion by a random angle and adds coordinate noise; otherwise the first conformer is used."""

import math
from typing import NamedTuple

import torch

GEOMETRIES = ("smiles_conf", "stochastic")
MAX_TORSIONS = 8  # rotated per linker; the mean number of usable torsions is 3.6
MAX_ROTATION = 180.0  # degrees


class PackedLinkers(NamedTuple):
    atomic_numbers: torch.Tensor  # [M]
    positions: torch.Tensor  # [M, 3]
    segments: torch.Tensor  # [M] slot of every atom
    count: int  # slots
    atom_counts: torch.Tensor  # [count] float, atoms of the linker in every slot


def rotated(points: torch.Tensor, origin: torch.Tensor, axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation of points [S, A, 3] about the line (origin [S, 3], axis [S, 3]) by angle [S, 1]:
    p' = p cos t + (k x p) sin t + k (k . p)(1 - cos t), p relative to the origin."""
    unit = (axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8))[:, None]  # [S, 1, 3]
    relative = points - origin[:, None]
    cosine, sine = torch.cos(angle)[:, :, None], torch.sin(angle)[:, :, None]
    return (
        origin[:, None]
        + relative * cosine
        + torch.cross(unit.expand_as(relative), relative, dim=-1) * sine
        + unit * (relative * unit).sum(-1, keepdim=True) * (1 - cosine)
    )


def resample_torsions(
    positions: torch.Tensor,
    torsions: torch.Tensor,
    branches: torch.Tensor,
    usable: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Every usable torsion (a, b, c, d) [S, T, 4] of every conformer [S, A, 3] rotated about its bond b-c by a uniform
    angle in +-180 degrees, moving the atoms of branches [S, T, A] (the side of c); batched over slots."""
    size, atoms, _ = positions.shape
    slots = torch.arange(size, device=positions.device)
    rounds = int(usable.clamp(max=MAX_TORSIONS).max().item()) if size else 0
    for torsion in range(min(torsions.shape[1], rounds)):
        moved = branches[:, torsion].bool()  # [S, A]
        live = (torsion < usable) & moved.any(-1)
        if not bool(live.any()):
            continue
        b, c = torsions[:, torsion, 1].clamp(0, atoms - 1), torsions[:, torsion, 2].clamp(0, atoms - 1)
        origin = positions[slots, b]
        axis = positions[slots, c] - origin
        angle = (torch.rand(size, 1, device=positions.device, generator=generator) * 2 - 1) * (
            MAX_ROTATION * math.pi / 180.0
        )
        take = moved & live[:, None] & (axis.norm(dim=-1) > 1e-6)[:, None]
        positions = torch.where(take[..., None], rotated(positions, origin, axis, angle), positions)
    return positions


def sample_linkers(
    geometry: str,
    linker_ids: torch.Tensor,
    linker_counts: torch.Tensor,
    table: dict[str, torch.Tensor],
    training: bool,
    noise: float = 0.10,
    generator: torch.Generator | None = None,
) -> PackedLinkers:
    """linker_ids [B, L] rows of `table` (LinkerTable.rows), linker_counts [B] filled slots."""
    assert geometry in GEOMETRIES
    device = linker_ids.device
    filled = torch.arange(linker_ids.shape[1], device=device)[None, :] < linker_counts[:, None]  # [B, L]
    structure, slot = filled.nonzero(as_tuple=True)
    if structure.numel() == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return PackedLinkers(empty, torch.zeros(0, 3, device=device), empty, 0, torch.zeros(0, device=device))
    ids = linker_ids[structure, slot].long()
    stochastic = geometry == "stochastic" and training
    if stochastic:
        drawn = torch.randint(table["conf"].shape[1], (len(ids),), device=device, generator=generator)
        positions = table["conf"][ids, drawn].float()  # [S, A, 3]
    else:
        positions = table["conf"][ids, 0].float()
    atomic_numbers, atom_counts = table["conf_z"][ids].long(), table["conf_n"][ids].long()
    live = torch.arange(atomic_numbers.shape[1], device=device)[None, :] < atom_counts[:, None]  # [S, A]
    if stochastic:
        positions = resample_torsions(
            positions, table["tors"][ids], table["branch"][ids], table["n_usable"][ids], generator
        )
        positions = positions + torch.randn(positions.shape, device=device, generator=generator) * noise
    count = live.sum(1, keepdim=True).clamp_min(1)
    centroid = (positions * live[..., None]).sum(1, keepdim=True) / count[..., None]
    positions = (positions - centroid) * live[..., None]
    segment, atom = live.nonzero(as_tuple=True)  # row-major: atoms grouped by segment
    return PackedLinkers(
        atomic_numbers[segment, atom], positions[segment, atom], segment, len(ids), atom_counts.float()
    )
