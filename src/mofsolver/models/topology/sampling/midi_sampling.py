# midi_sampling.py
"""Sampling of Topology MiDi. 'joint': connectivity, channels and coordinates from noise on one clock; 'place': the
connectivity of the batch (reference or generated) held clean, the coordinates only. Coordinates follow the
predictor-corrector of the variance-exploding diffusion. Fast options: n_steps < T visits evenly strided times (the
predictor jumps sigma_t -> sigma_s exactly, the reveal uses the exact (t - s) / t posterior), corrector=False drops
the Langevin step, bf16 runs the network under bf16 autocast."""

import numpy as np
import torch

from mofsolver.models.linker_encoder.gathered_embeddings import GatheredEmbeddings
from mofsolver.models.nn.sigma_schedule import SigmaSchedule
from mofsolver.models.topology.data.coarse_batch import CoarseBatch

from ..connectivity_diffusion import channel_mask, ordinary_free
from ..connectivity_reveal import masked_start, reveal_connectivity
from ..topology_midi import TopologyMiDi


def visited_times(steps: int, n_steps: int | None) -> list[int]:
    if n_steps is None or n_steps >= steps:
        return list(range(steps, 0, -1))
    return sorted({int(round(v)) for v in np.linspace(steps, 1, n_steps)}, reverse=True)


@torch.no_grad()
def sample_midi(
    model: TopologyMiDi,
    batch: CoarseBatch,
    linker: GatheredEmbeddings,
    schedule: SigmaSchedule,
    steps: int,
    mode: str = "joint",
    step_lr: float = 1e-5,
    generator: torch.Generator | None = None,
    log_prior: tuple[float, float] = (0.0, 0.0),
    n_steps: int | None = None,
    corrector: bool = True,
    bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (state [B, n, n], channels [B, n, n, K], points [B, N, 3])."""
    size, device = len(batch.rows), batch.free_mask.device
    real = batch.point_mask.unsqueeze(-1).float()
    if mode == "joint":
        state, channels, variables, active = masked_start(batch, True)
    else:
        state, channels, variables = batch.adjacency.clone(), batch.channels.clone(), channel_mask(batch)
        active = ordinary_free(batch) | ordinary_free(batch).transpose(1, 2)
    x = torch.rand((size, batch.points.shape[1], 3), device=device, generator=generator) * real
    times = visited_times(steps, n_steps)

    def network(*inputs: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            ordinary, channel, score = model(*inputs)
        return ordinary.float(), channel.float(), score.float()

    for i, t in enumerate(times):
        s = times[i + 1] if i + 1 < len(times) else 0
        time = torch.full((size,), t, device=device, dtype=torch.long)
        connectivity_time = time if mode == "joint" else torch.zeros_like(time)
        sigma, norm = schedule.sigmas[time].view(size, 1, 1), schedule.sigmas_norm[time].view(size, 1, 1)
        sigma_next = schedule.sigmas[torch.full_like(time, s)].view(size, 1, 1) if s > 0 else torch.zeros_like(sigma)
        if corrector:  # Langevin step at sigma_t
            score = network(state, channels, batch, connectivity_time, time, linker, x)[2]
            noise = torch.randn(x.shape, device=device, generator=generator) if s > 0 else torch.zeros_like(x)
            step = step_lr * (sigma / schedule.sigma_begin) ** 2
            x = ((x - step * (score * norm.sqrt()) + (2 * step).sqrt() * noise) % 1.0) * real
        ordinary, channel, score = network(state, channels, batch, connectivity_time, time, linker, x)
        noise = torch.randn(x.shape, device=device, generator=generator) if s > 0 else torch.zeros_like(x)
        variance = sigma**2 - sigma_next**2  # predictor: sigma_t -> sigma_s
        deviation = ((sigma_next**2 * (sigma**2 - sigma_next**2)) / sigma**2).sqrt()
        x = ((x - variance * (score * norm.sqrt()) + deviation * noise) % 1.0) * real
        if mode == "joint":
            state, channels = reveal_connectivity(
                state, channels, (ordinary, channel), batch, (variables, active), (t, s), log_prior, generator
            )
    return state, channels, x
