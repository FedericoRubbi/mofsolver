# indexing_mdlm.py
"""Indexing MDLM (arm D): masked discrete diffusion over the Miller indices of the observed peaks."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mofsolver.core.representation.reflections.label_classes import LABEL_CLASSES, MASK, MAX_INDEX, NONE
from mofsolver.models.nn.transformer_trunk import TransformerTrunk

from .peak_batch import PeakBatch
from .peak_embedding import PeakEmbedding
from .proposal_model import ProposalModel

MIN_MASKING_RATE = 1e-3


class IndexingMDLM(ProposalModel):
    """Three label classes per peak (h, k, l), predicted from the peak tokens plus the embeddings of the current labels
    by a bidirectional transformer."""

    SAMPLING_STEPS = 32

    def __init__(self, width: int = 384, layers: int = 8, heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.peak_embedding = PeakEmbedding(width)
        self.label_embeddings = nn.ModuleList([nn.Embedding(LABEL_CLASSES + 1, width) for _ in range(3)])
        self.trunk = TransformerTrunk(width, layers, heads, 4 * width, dropout)
        self.label_heads = nn.ModuleList([nn.Linear(width, LABEL_CLASSES) for _ in range(3)])

    def logits(self, batch: PeakBatch, labels: torch.Tensor) -> torch.Tensor:
        """Labels [B, R, 3] (MASK where unknown) -> logits [B, R, 3, C]."""
        assert labels.shape == (*batch.mask.shape, 3)
        tokens = self.peak_embedding(batch) + sum(self.label_embeddings[j](labels[..., j]) for j in range(3))
        hidden = self.trunk(tokens, ~batch.mask)  # [B, R, width]
        return torch.stack([head(hidden) for head in self.label_heads], 2).float()

    def loss(self, batch: PeakBatch, generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
        """Every live label masked with probability t ~ U(1e-3, 1); cross-entropy on the masked labels weighted by
        1 / t (the ELBO of the absorbing process), averaged over the live labels."""
        labels, mask = batch.labels, batch.mask
        rate = torch.rand(len(labels), 1, 1, device=labels.device, generator=generator)
        rate = rate * (1 - MIN_MASKING_RATE) + MIN_MASKING_RATE  # [B, 1, 1]
        masked = (torch.rand(labels.shape, device=labels.device, generator=generator) < rate) & mask[..., None]
        logits = self.logits(batch, torch.where(masked, torch.full_like(labels, MASK), labels.clamp(min=0)))
        flat_logits, flat_labels = logits.reshape(-1, LABEL_CLASSES), labels.clamp(min=0).reshape(-1)
        cross_entropy = F.cross_entropy(flat_logits, flat_labels, reduction="none").view(labels.shape)  # [B, R, 3]
        weight = masked.float() / rate
        loss = (cross_entropy * weight).sum() / mask.sum().clamp(min=1) / 3
        with torch.no_grad():
            accuracy = ((logits.argmax(-1) == labels) & masked).sum() / masked.sum().clamp(min=1)
        return loss, {"loss": loss.item(), "acc_masked": accuracy.item()}

    @torch.no_grad()
    def sample(
        self,
        batch: PeakBatch,
        steps: int = SAMPLING_STEPS,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
        noise: float = 1.0,
        initial: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MaskGIT-style unmasking: at every step all masked labels are drawn, the most confident ones (Gumbel noise
        annealed to zero) are kept and the others masked again, the number still masked following
        n cos(pi s / 2 S). `initial` [B, R, 3] (MASK where unknown) starts from a partial labelling; only its masked
        labels are scheduled. -> classes [B, R, 3], NONE for peaks left unindexed."""
        mask = batch.mask
        size, peaks = mask.shape
        assert initial is None or initial.shape == (size, peaks, 3)
        if initial is None:
            labels = torch.full((size, peaks, 3), MASK, dtype=torch.long, device=mask.device)
        else:
            labels = torch.where(mask[..., None], initial, torch.full_like(initial, MASK))
        live = mask[..., None].expand(-1, -1, 3)
        scheduled = ((labels == MASK) & live).sum((1, 2))  # [B]
        dead = (~live).reshape(size, -1).sum(1)  # [B]
        positions = torch.arange(3 * peaks, device=mask.device).expand(size, -1)
        for step in range(steps):
            probabilities = torch.softmax(self.logits(batch, labels) / max(temperature, 1e-6), -1)  # [B, R, 3, C]
            pick = torch.multinomial(probabilities.view(-1, LABEL_CLASSES), 1, generator=generator).view(size, peaks, 3)
            confidence = torch.gather(probabilities, -1, pick[..., None])[..., 0].log()
            uniform = torch.rand(confidence.shape, device=confidence.device, generator=generator).clamp(1e-9, 1)
            gumbel = -torch.log(-torch.log(uniform))
            confidence = confidence + noise * (1 - (step + 1) / steps) * gumbel
            masked = (labels == MASK) & live
            confidence = torch.where(masked, confidence, torch.full_like(confidence, float("inf")))  # committed stay
            confidence = torch.where(live, confidence, torch.full_like(confidence, -float("inf")))
            still_masked = (scheduled.float() * math.cos(math.pi / 2 * (step + 1) / steps)).floor().long()  # [B]
            # rank of every label by confidence: the dead ones and the least confident masked ones stay masked
            order = confidence.view(size, -1).argsort(1)
            rank = torch.empty_like(order).scatter_(1, order, positions)
            remask = (rank < (dead + still_masked)[:, None]).view(size, peaks, 3) & masked
            labels = torch.where(remask, torch.full_like(labels, MASK), torch.where(masked, pick, labels))
        return labels

    def proposals(self, batch: PeakBatch, generator: torch.Generator | None, steps: int) -> list[tuple]:
        return self.labellings(batch, steps, generator)

    def labellings(
        self,
        batch: PeakBatch,
        steps: int,
        generator: torch.Generator | None,
        temperature: float = 1.0,
        initial: torch.Tensor | None = None,
    ) -> list[tuple]:
        """("labels", hkl [n, 3], indexed [n]) per list, sampled from `initial` when given."""
        labels = self.sample(batch, steps, temperature, generator, initial=initial).cpu().numpy()  # [B, R, 3]
        counts = batch.mask.sum(1).tolist()
        return [
            ("labels", classes[:n].astype(np.int64) - MAX_INDEX, (classes[:n] < NONE).all(1))
            for classes, n in zip(labels, counts, strict=True)
        ]
