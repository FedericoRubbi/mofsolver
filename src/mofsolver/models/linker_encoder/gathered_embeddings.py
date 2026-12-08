# gathered_embeddings.py
"""Linker embeddings of the nodes of a batch of Topology MiDi."""

from typing import NamedTuple

import torch


class GatheredEmbeddings(NamedTuple):
    graph: torch.Tensor  # [b, n, 256] h_2D of the type of every block node, 0 elsewhere
    descriptors: torch.Tensor  # [b, n, 22]
    conformers: torch.Tensor  # [b, n, 8, 256] f_3D of up to eight conformers
    n_conformers: torch.Tensor  # [b, n] long
    candidate_features: torch.Tensor  # [b, n, Kmax, 384] [u_c ; mean v_c] of every candidate rank, 0 beyond them
    candidate_valid: torch.Tensor  # [b, n, Kmax] bool, real candidates (not the wildcard)
