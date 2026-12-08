# training_batches.py
"""Training batches of the diffusion models, made on the device at every step."""

import torch

from mofsolver.core.crystal.cell_metric import MAX_ANGLE, MIN_ANGLE
from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN
from mofsolver.core.representation.reflections.label_classes import IGNORE, MAX_INDEX, NONE
from mofsolver.core.representation.reflections.reflection_bins import (
    MIN_INTENSITY,
    intensity_level,
    two_theta_bin,
    two_theta_of_bin,
)
from mofsolver.core.representation.reflections.reflection_tokens import MAX_REFLECTIONS
from mofsolver.models.lattice_diffusion.cell_coordinates import (
    cell_from_metric,
    metric_from_cell,
    metric_from_vector,
    metric_to_vector,
    two_theta_from_q,
)
from mofsolver.models.lattice_diffusion.list_error_model import ListErrorModel
from mofsolver.models.lattice_diffusion.peak_batch import PeakBatch

from .index_split import IndexSplit

EDGE_JITTER, ANGLE_JITTER = 0.03, 2.0  # relative, degrees
SPURIOUS_SLOTS = 16
DEAD_KEY = 1e12


class TrainingBatches:
    """Symmetry-preserving perturbation of the cell, peak positions recomputed from it, the error model of the
    Reflection Transformer's lists applied to a fraction of the structures, quantisation to the resolution of those
    lists, at most MAX_REFLECTIONS peaks."""

    def __init__(
        self,
        split: IndexSplit,
        jitter: float = 1.0,
        error_model: ListErrorModel | None = None,
        error_probability: float = 0.8,
    ) -> None:
        self.split = split
        self.jitter = jitter
        self.error_model = error_model
        self.error_probability = error_probability

    def make(self, indices: torch.Tensor, generator: torch.Generator | None = None) -> PeakBatch:
        assert indices.dim() == 1
        split, device = self.split, self.split.device
        metric = split.metric[indices]  # [B, 3, 3]
        if self.jitter:
            metric = self.jitter_metric(metric, split.projection[indices], self.jitter, generator)
        hkl = split.hkl[indices].double()  # [B, K, 3]
        q = torch.einsum("bki,bij,bkj->bk", hkl, torch.linalg.inv(metric), hkl)  # Q(h) = h^T G* h  [B, K]
        two_theta = two_theta_from_q(q)
        intensity = split.intensity[indices].double()  # [B, K]
        live = torch.arange(hkl.shape[1], device=device)[None] < split.count[indices][:, None]
        live = live & (two_theta > TWO_THETA_MIN) & (two_theta < TWO_THETA_MAX)
        labels = hkl.long().clamp(-MAX_INDEX, MAX_INDEX) + MAX_INDEX  # [B, K, 3]
        if self.error_model is not None:
            two_theta, intensity, live, labels = self._with_errors(two_theta, intensity, live, labels, generator)
        bins, levels = two_theta_bin(two_theta), intensity_level(intensity)
        # 2theta ascending, ties by decreasing intensity, dead peaks last
        key = torch.where(live, bins.double() * 100 - levels.double(), torch.full_like(two_theta, DEAD_KEY))
        order = key.argsort(1)[:, :MAX_REFLECTIONS]  # [B, R]
        mask = torch.gather(live, 1, order)
        bins, levels = torch.gather(bins, 1, order), torch.gather(levels, 1, order)
        labels = torch.gather(labels, 1, order[:, :, None].expand(-1, -1, 3))
        labels = torch.where(mask[:, :, None], labels, torch.full_like(labels, IGNORE))
        return PeakBatch(two_theta_of_bin(bins), bins, levels, mask, labels, metric)

    @staticmethod
    def jitter_metric(
        metric: torch.Tensor, projection: torch.Tensor, magnitude: float = 1.0, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Edges scaled by up to 3 % and angles moved by up to 2 degrees (times magnitude), the change of the six
        entries of G projected on the metrics the holohedry preserves; G is kept where the result is not positive
        definite."""
        assert metric.shape[1:] == (3, 3) and projection.shape[1:] == (6, 6)
        cell = cell_from_metric(metric)  # [B, 6]

        def uniform() -> torch.Tensor:
            return torch.rand(len(metric), 3, device=metric.device, dtype=metric.dtype, generator=generator) * 2 - 1

        perturbed = cell.clone()
        perturbed[:, :3] = cell[:, :3] * (1 + EDGE_JITTER * magnitude * uniform())
        perturbed[:, 3:] = (cell[:, 3:] + ANGLE_JITTER * magnitude * uniform()).clamp(MIN_ANGLE, MAX_ANGLE)
        change = metric_to_vector(metric_from_cell(perturbed) - metric)  # [B, 6]
        jittered = metric + metric_from_vector(torch.einsum("bij,bj->bi", projection.to(metric.dtype), change))
        positive = (torch.linalg.eigvalsh(jittered) > 0).all(1)
        return torch.where(positive[:, None, None], jittered, metric)

    def _with_errors(
        self,
        two_theta: torch.Tensor,
        intensity: torch.Tensor,
        live: torch.Tensor,
        labels: torch.Tensor,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lost reflections, 2theta and intensity errors, and up to SPURIOUS_SLOTS spurious peaks (label NONE), on the
        structures drawn with probability error_probability: [B, K] -> [B, K + S]."""
        errors, device = self.error_model, two_theta.device
        size, count = two_theta.shape
        applied = torch.rand(size, 1, device=device, generator=generator) < self.error_probability  # [B, 1]
        dropped = torch.rand(size, count, device=device, generator=generator, dtype=torch.float64)
        live = live & ~(applied & (dropped < errors.drop_probability(intensity)))
        shift = errors.sample(errors.two_theta_errors, (size, count), generator)
        two_theta = torch.where(applied, two_theta + shift, two_theta)
        scale = torch.exp(errors.sample(errors.log_intensity_errors, (size, count), generator))
        intensity = torch.where(applied, intensity * scale, intensity).clamp(MIN_INTENSITY, 1.0)
        rate = torch.full((size,), errors.spurious_rate, device=device)
        spurious_count = torch.poisson(rate, generator=generator).long().clamp(max=SPURIOUS_SLOTS)  # [B]
        spurious = (torch.arange(SPURIOUS_SLOTS, device=device)[None] < spurious_count[:, None]) & applied  # [B, S]
        spurious_two_theta = errors.sample(errors.spurious_two_theta, (size, SPURIOUS_SLOTS), generator)
        spurious_intensity = 10 ** errors.sample(errors.spurious_log_intensity, (size, SPURIOUS_SLOTS), generator)
        two_theta = torch.cat([two_theta, spurious_two_theta], 1)
        intensity = torch.cat([intensity, spurious_intensity.clamp(MIN_INTENSITY, 1.0)], 1)
        live = torch.cat([live, spurious], 1) & (two_theta > TWO_THETA_MIN) & (two_theta < TWO_THETA_MAX)
        none = torch.full((size, SPURIOUS_SLOTS, 3), NONE, device=device, dtype=torch.long)
        return two_theta, intensity, live, torch.cat([labels, none], 1)
