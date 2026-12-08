# linker_branch.py
"""The linker token of a structure: its linkers encoded one by one, pooled, projected to the model width; in training
replaced by a learned null token with probability cond_drop."""

import torch
from torch import nn

from mofsolver.models.nn.segments import segment_mean_max
from mofsolver.models.reflection_transformer.data.linker_geometry import sample_linkers
from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_batch import PatternBatch
from mofsolver.models.reflection_transformer.linker_encoders.egnn import EGNN
from mofsolver.models.reflection_transformer.linker_encoders.tensor_transformer import TensorTransformer

LINKER_WIDTH = 128
ENCODERS = {"tensor_tf": TensorTransformer, "egnn": EGNN}  # parameters matched within 5 % (297k and 311k)


class LinkerBranch(nn.Module):
    def __init__(self, encoder: str, width: int, geometry: str, noise: float, drop: float) -> None:
        super().__init__()
        self.geometry, self.noise, self.drop = geometry, noise, drop
        self.encoder = ENCODERS[encoder](output=LINKER_WIDTH)
        self.projection = nn.Sequential(nn.Linear(2 * LINKER_WIDTH, 256), nn.GELU(), nn.Linear(256, width))
        self.null_token = nn.Parameter(torch.zeros(1, width))

    def forward(self, batch: PatternBatch, table: LinkerTable, training: bool) -> torch.Tensor:
        """-> [B, width]."""
        linker_ids, counts = batch.linker_ids, batch.linker_counts
        size, device = len(linker_ids), linker_ids.device
        # float32 outside autocast: the mantissa of bf16 does not keep the encoder rotation invariant
        with torch.autocast("cuda", enabled=False):
            rows, remapped = table.rows(linker_ids)
            linkers = sample_linkers(self.geometry, remapped, counts, rows, training, self.noise)
            embeddings = self.encoder(linkers)  # [slots, 128]
        structure = (torch.arange(linker_ids.shape[1], device=device)[None, :] < counts[:, None]).nonzero(
            as_tuple=True
        )[0]
        token = self.projection(segment_mean_max(embeddings.float(), structure, size))  # [B, width]
        if self.drop > 0 and training:
            keep = (torch.rand(size, 1, device=device) >= self.drop).float()
            token = keep * token + (1 - keep) * self.null_token.expand(size, -1)
        return token
