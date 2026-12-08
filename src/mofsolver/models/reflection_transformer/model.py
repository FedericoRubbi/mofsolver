# model.py
"""Reflection Transformer (thesis, Section 'Reflection Transformer, Architecture'): transformer encoder over patches of
the profile plus one linker token, causal decoder over the reflection list."""

import torch
from torch import nn

from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_batch import PatternBatch

from .config import TransformerConfig
from .linker_branch import LinkerBranch
from .list_decoder import ListDecoder
from .patch_encoder import PatchEncoder


class ReflectionTransformer(nn.Module):
    """With aux_lattice, a direct lattice head on the pooled encoder memory (ablation)."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        width, feedforward = config.d_model, config.feedforward()
        self.linker_branch = (
            LinkerBranch(config.lig_enc, width, config.geom, config.geom_noise, config.cond_drop)
            if config.use_lig
            else None
        )
        self.patch_encoder = PatchEncoder(width, config.enc_layers, config.heads, feedforward, config.dropout)
        self.decoder = ListDecoder(width, config.dec_layers, config.heads, feedforward, config.dropout, config.max_refl)
        self.lattice_head = None
        if config.aux_lattice:
            layers = [nn.Linear(width, 256), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(256, 6)]
            self.lattice_head = nn.Sequential(*layers)

    def encode(self, batch: PatternBatch, table: LinkerTable, training: bool) -> torch.Tensor:
        """-> memory [B, S, width]."""
        if self.linker_branch is None:
            return self.patch_encoder(batch.profile)
        token = self.linker_branch(batch, table, training)  # [B, width]
        return self.patch_encoder(batch.profile, token.unsqueeze(1).to(batch.profile.dtype))

    def forward(
        self, batch: PatternBatch, table: LinkerTable, tokens: torch.Tensor, positions: int, training: bool = True
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """Teacher-forced logits of the decoder (one [B, P, classes] per column) and the direct lattice [B, 6]."""
        memory = self.encode(batch, table, training)
        logits = self.decoder(tokens, memory, positions)
        lattice = self.lattice_head(memory.mean(1)) if self.lattice_head is not None else None
        return logits, lattice

    def parameter_counts(self) -> dict[str, int]:
        def count(module: nn.Module | None) -> int:
            return sum(p.numel() for p in module.parameters()) if module is not None else 0

        parts = {
            "pxrd_enc": self.patch_encoder,
            "decoder": self.decoder,
            "ligand": self.linker_branch,
            "aux": self.lattice_head,
        }
        return {name: count(module) for name, module in parts.items()} | {"total": count(self)}
