# list_error_model.py
"""Error model of the Reflection Transformer's lists, fitted on its validation lists: intensity-dependent loss of
reflections, position and intensity errors, spurious peaks."""

import json
from pathlib import Path

import numpy as np
import torch

from mofsolver.core.representation.reflections.reflection_lists import ReflectionLists
from mofsolver.evaluation.metrics.lattice.truth_table import TruthTable

MATCH_WINDOW = 0.10  # degrees
DROP_EDGES = np.linspace(-2, 0, 11)  # log10 I
QUANTILES = np.linspace(0, 1, 101)


class ListErrorModel:
    """Samplers on a device of a fitted model: the probability that a reflection is lost by log-intensity bin, the
    quantiles of the 2theta and log-intensity errors of the matched peaks, the rate and the quantiles of the spurious
    peaks."""

    def __init__(self, path: str | Path, device: torch.device) -> None:
        stored = json.loads(Path(path).read_text())

        def table(key: str) -> torch.Tensor:
            return torch.tensor(stored[key], dtype=torch.float64, device=device)

        self.drop_edges, self.drop_probabilities = table("drop_logI_edges"), table("drop_p")
        self.two_theta_errors, self.log_intensity_errors = table("dtt_quantiles"), table("dlogI_quantiles")
        self.spurious_rate = float(stored["spur_rate"])
        self.spurious_two_theta, self.spurious_log_intensity = table("spur_tt_quantiles"), table("spur_logI_quantiles")

    @staticmethod
    def sample(quantiles: torch.Tensor, shape: tuple[int, ...], generator: torch.Generator | None) -> torch.Tensor:
        """Inverse-CDF draws, linear between the stored quantiles."""
        uniform = torch.rand(shape, device=quantiles.device, dtype=quantiles.dtype, generator=generator)
        u = uniform * (len(quantiles) - 1)
        low = u.floor().long().clamp(max=len(quantiles) - 2)
        fraction = u - low
        return quantiles[low] * (1 - fraction) + quantiles[low + 1] * fraction

    def drop_probability(self, intensity: torch.Tensor) -> torch.Tensor:
        bins = torch.bucketize(torch.log10(intensity.clamp(min=1e-6)), self.drop_edges[1:-1])
        return self.drop_probabilities[bins]

    @staticmethod
    def match(predicted: np.ndarray, true: np.ndarray) -> list[tuple[int, int]]:
        """Greedy one-to-one pairs (predicted, true) by increasing 2theta distance, within MATCH_WINDOW."""
        distance = np.abs(predicted[:, None] - true[None, :])  # [n, m]
        rows, columns = np.nonzero(distance <= MATCH_WINDOW)
        order = np.argsort(distance[rows, columns])
        used_predicted, used_true, pairs = set(), set(), []
        for p, t in zip(rows[order], columns[order], strict=True):
            if p not in used_predicted and t not in used_true:
                used_predicted.add(p)
                used_true.add(t)
                pairs.append((p, t))
        return pairs

    @classmethod
    def fit(cls, sticks: dict, lists: ReflectionLists) -> dict:
        """Statistics of the greedy lists against the observable reflections of the same structures."""
        assert lists.ids == [str(identity) for identity in sticks["ids"]]
        true_counts, drop_counts = np.zeros(10), np.zeros(10)
        two_theta_errors, log_intensity_errors, spurious_counts = [], [], []
        spurious_two_theta, spurious_log_intensity = [], []
        for i in range(len(lists.ids)):
            _, true_two_theta, true_intensity = TruthTable.observable_reflections(
                *(sticks[key][i] for key in ("st_p", "st_v", "st_h", "st_n"))
            )
            _, two_theta, intensity = lists.decoded(i)
            pairs = cls.match(two_theta, true_two_theta)
            matched_predicted, matched_true = {p for p, _ in pairs}, {t for _, t in pairs}
            bins = np.clip(np.digitize(np.log10(true_intensity), DROP_EDGES) - 1, 0, 9)
            np.add.at(true_counts, bins, 1)
            np.add.at(drop_counts, bins[[t for t in range(len(true_two_theta)) if t not in matched_true]], 1)
            for p, t in pairs:
                two_theta_errors.append(two_theta[p] - true_two_theta[t])
                log_intensity_errors.append(np.log(intensity[p] / true_intensity[t]))
            spurious = [p for p in range(len(two_theta)) if p not in matched_predicted]
            spurious_counts.append(len(spurious))
            spurious_two_theta += list(two_theta[spurious])
            spurious_log_intensity += list(np.log10(intensity[spurious]))
        return {
            "drop_logI_edges": DROP_EDGES.tolist(),
            "drop_p": (drop_counts / np.maximum(true_counts, 1)).tolist(),
            "drop_n_true": true_counts.tolist(),
            "dtt_quantiles": np.quantile(two_theta_errors, QUANTILES).tolist(),
            "dlogI_quantiles": np.quantile(log_intensity_errors, QUANTILES).tolist(),
            "spur_rate": float(np.mean(spurious_counts)),
            "spur_tt_quantiles": np.quantile(spurious_two_theta, QUANTILES).tolist(),
            "spur_logI_quantiles": np.quantile(spurious_log_intensity, QUANTILES).tolist(),
            "summary": {
                "overall_drop": float(drop_counts.sum() / true_counts.sum()),
                "dtt_abs_median": float(np.median(np.abs(two_theta_errors))),
                "dtt_abs_p90": float(np.quantile(np.abs(two_theta_errors), 0.9)),
                "dlogI_abs_median": float(np.median(np.abs(log_intensity_errors))),
                "spur_per_structure": float(np.mean(spurious_counts)),
            },
        }
