# lattice_accuracy.py
"""Accuracy of the cells fitted to generated lists. A list without a plausible fitted cell counts as a failure and
gets the median Fair-MOF cell, so that the few fits with edges of 10^4 A do not dominate the mean errors."""

import numpy as np
import torch
import torch.nn.functional as F

from mofsolver.core.crystal.cell_metric import is_plausible_cell
from mofsolver.core.lattice.indexing.list_cell_fit import ListCellFit
from mofsolver.core.representation.reflections.reflection_bins import MIN_INTENSITY
from mofsolver.core.representation.reflections.reflection_tokens import decode

FALLBACK = np.array([15.0, 17.0, 21.0, 90.0, 95.0, 90.0], dtype=np.float64)
TOLERANCES = {"match_5": (0.05, 5.0), "match_10": (0.10, 10.0)}  # relative edge error, angle error (degrees)


def cells_from_tokens(
    tokens: torch.Tensor, counts: torch.Tensor, intensity_weights: bool = True
) -> tuple[np.ndarray, list[dict]]:
    """Generated lists [B, R, 6] -> fitted cells [B, 6] (weights sqrt(I)) and the fit information of each."""
    tokens, counts = tokens.detach().cpu().numpy(), counts.detach().cpu().numpy()
    cells, infos = [], []
    for records, count in zip(tokens, counts, strict=True):
        count = int(count)
        if count < 2:
            cells.append(FALLBACK.copy())
            infos.append({"ok": False, "reason": "empty list", "n_used": count})
            continue
        hkl, two_theta, intensity = decode(records, count)
        weights = np.sqrt(np.clip(intensity, MIN_INTENSITY, 1.0)) if intensity_weights else None
        cell, info = ListCellFit.fit(hkl, two_theta, weights=weights)
        info["ok"] = cell is not None and is_plausible_cell(cell)
        if cell is not None and not info["ok"]:
            info["reason"] = "implausible cell"
        cells.append(cell if info["ok"] else FALLBACK.copy())
        infos.append(info)
    return np.stack(cells), infos


def errors_within(predicted: np.ndarray, true: np.ndarray, relative: float, angle: float) -> np.ndarray:
    """[B] bool: every edge within `relative` and every angle within `angle` degrees."""
    error = np.abs(predicted - true)
    return (error[:, :3] / np.maximum(true[:, :3], 1e-6) < relative).all(1) & (error[:, 3:] < angle).all(1)


def lattice_metrics(predicted: np.ndarray, true: np.ndarray, prefix: str = "") -> dict[str, float]:
    predicted, true = np.asarray(predicted, dtype=np.float64), np.asarray(true, dtype=np.float64)
    error = np.abs(predicted - true)
    relative = error[:, :3] / np.maximum(true[:, :3], 1e-6)
    metrics = {
        "mae_len": float(error[:, :3].mean()),
        "mae_ang": float(error[:, 3:].mean()),
        "mape_len": float(relative.mean() * 100),
        **{
            name: float(errors_within(predicted, true, *tolerance).mean() * 100)
            for name, tolerance in TOLERANCES.items()
        },
        "medae_len": float(np.median(error[:, :3])),
        "medae_ang": float(np.median(error[:, 3:])),
    }
    return {prefix + key: value for key, value in metrics.items()}


def direct_lattice_loss(predicted: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Smooth L1 of the direct lattice head (ablation) against (ln a, ln b, ln c, angles / 90)."""
    target = torch.cat([cells[:, :3].clamp_min(1e-3).log(), cells[:, 3:] / 90.0], 1)
    return F.smooth_l1_loss(predicted, target, beta=0.5)


def by_subset(
    subsets: dict[str, np.ndarray], predicted: np.ndarray, true: np.ndarray, reranked: np.ndarray | None
) -> dict:
    """lattice_metrics of the members of every non-empty subset (and of the reranked cells, prefixed rr_)."""
    out = {}
    for name, members in subsets.items():
        members = np.asarray(members)
        if members.sum() == 0:
            continue
        out[name] = lattice_metrics(predicted[members], true[members])
        if reranked is not None:
            out[name].update(lattice_metrics(reranked[members], true[members], "rr_"))
        out[name]["n"] = int(members.sum())
    return out
