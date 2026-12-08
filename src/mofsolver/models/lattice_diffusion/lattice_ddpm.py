# lattice_ddpm.py
"""Lattice DDPM (arm L): diffusion over the cell, conditioned on the observed peaks."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from mofsolver.models.nn.fourier_features import fourier_features
from mofsolver.models.nn.transformer_trunk import TransformerTrunk

from .cell_coordinates import cell_coordinates, metric_from_cell_coordinates
from .peak_batch import PeakBatch
from .peak_embedding import PeakEmbedding
from .proposal_model import ProposalModel

TIME_FREQUENCIES, TIME_MAX_FREQUENCY = 32, 1000.0
LATE_TIME = 0.2


class LatticeDDPM(ProposalModel):
    """Standardised cell coordinates y0 diffused as y_t = cos(pi t / 2) y0 + sin(pi t / 2) eps; a cell token, the
    embedding of y_t plus a learned vector, is prepended to the peak tokens, the time embedding is added to all tokens,
    and the cell token predicts the velocity v = cos(pi t / 2) eps - sin(pi t / 2) y0."""

    SAMPLING_STEPS = 50

    def __init__(
        self,
        width: int = 384,
        layers: int = 8,
        heads: int = 8,
        dropout: float = 0.0,
        target_mean: torch.Tensor | None = None,
        target_std: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.peak_embedding = PeakEmbedding(width)
        self.cell_projection = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
        self.time_projection = nn.Sequential(nn.Linear(2 * TIME_FREQUENCIES, width), nn.GELU(), nn.Linear(width, width))
        self.cell_token = nn.Parameter(torch.zeros(1, 1, width))
        self.trunk = TransformerTrunk(width, layers, heads, 4 * width, dropout)
        self.velocity_head = nn.Linear(width, 6)
        mean = torch.zeros(6) if target_mean is None else torch.as_tensor(target_mean).float()
        std = torch.ones(6) if target_std is None else torch.as_tensor(target_std).float()
        self.register_buffer("target_mean", mean)
        self.register_buffer("target_std", std)

    @staticmethod
    def target_statistics(metric: torch.Tensor) -> dict[str, torch.Tensor]:
        """Mean and standard deviation of the cell coordinates of a training set of metrics [N, 3, 3]."""
        coordinates = cell_coordinates(metric).float()
        return {"target_mean": coordinates.mean(0).cpu(), "target_std": coordinates.std(0).cpu()}

    def velocity(self, batch: PeakBatch, noisy: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """y_t [B, 6], t [B] -> v [B, 6]."""
        assert noisy.shape == (len(time), 6)
        peaks = self.peak_embedding(batch)  # [B, R, width]
        time_embedding = self.time_projection(fourier_features(time, TIME_FREQUENCIES, TIME_MAX_FREQUENCY))[:, None]
        cell = self.cell_token + self.cell_projection(noisy)[:, None]  # [B, 1, width]
        padding = torch.cat([torch.zeros_like(batch.mask[:, :1]), ~batch.mask], 1)
        hidden = self.trunk(torch.cat([cell, peaks], 1) + time_embedding, padding)  # [B, 1 + R, width]
        return self.velocity_head(hidden[:, 0]).float()

    def standardised(self, metric: torch.Tensor) -> torch.Tensor:
        return (cell_coordinates(metric).float() - self.target_mean) / self.target_std

    def loss(self, batch: PeakBatch, generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
        """Mean squared error of the velocity at t ~ U(0, 1); also the error of the implied y0 in the units of y for
        t < 0.2."""
        clean = self.standardised(batch.metric)  # [B, 6]
        time = torch.rand(len(clean), device=clean.device, generator=generator)
        alpha, sigma = torch.cos(math.pi / 2 * time)[:, None], torch.sin(math.pi / 2 * time)[:, None]
        noise = torch.randn(clean.shape, device=clean.device, generator=generator)
        velocity = self.velocity(batch, alpha * clean + sigma * noise, time)
        loss = F.mse_loss(velocity, alpha * noise - sigma * clean)
        with torch.no_grad():
            predicted = alpha * (alpha * clean + sigma * noise) - sigma * velocity
            late = time < LATE_TIME
            error = ((predicted - clean) * self.target_std).abs()[late].mean().item() if late.any() else float("nan")
        return loss, {"loss": loss.item(), "y_abs_err_t<0.2": error}

    @torch.no_grad()
    def sample(
        self,
        batch: PeakBatch,
        steps: int = SAMPLING_STEPS,
        generator: torch.Generator | None = None,
        initial_metric: torch.Tensor | None = None,
        start: float = 1.0,
    ) -> torch.Tensor:
        """DDIM (eta = 0) from t = start to 0 -> metrics [B, 3, 3] float64. With initial_metric (SDEdit) the walk
        starts from that cell noised to `start` instead of from pure noise."""
        assert initial_metric is None or initial_metric.shape == (len(batch.mask), 3, 3)
        noisy = torch.randn(len(batch.mask), 6, device=batch.mask.device, generator=generator)
        if initial_metric is not None:
            clean = self.standardised(initial_metric)
            noisy = math.cos(math.pi / 2 * start) * clean + math.sin(math.pi / 2 * start) * noisy
        times = torch.linspace(start, 0, steps + 1, device=noisy.device)
        for now, following in zip(times[:-1], times[1:], strict=True):
            alpha, sigma = math.cos(math.pi / 2 * now), math.sin(math.pi / 2 * now)
            velocity = self.velocity(batch, noisy, torch.full((len(noisy),), float(now), device=noisy.device))
            clean = alpha * noisy - sigma * velocity
            noise = sigma * noisy + alpha * velocity
            noisy = math.cos(math.pi / 2 * following) * clean + math.sin(math.pi / 2 * following) * noise
        return metric_from_cell_coordinates((noisy * self.target_std + self.target_mean).double())

    def proposals(self, batch: PeakBatch, generator: torch.Generator | None, steps: int) -> list[tuple]:
        """("cell", G* [3, 3]) per list."""
        reciprocal = torch.linalg.inv(self.sample(batch, steps, generator)).cpu().numpy()  # [B, 3, 3]
        return [("cell", matrix) for matrix in reciprocal]
