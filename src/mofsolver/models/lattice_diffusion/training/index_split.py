# index_split.py
"""Canonical labels of one split (build_index: idx/<dataset>_<split>.npz) on a device, for the structures that have
them."""

import numpy as np
import torch

from mofsolver import paths


class IndexSplit:
    def __init__(self, dataset: str, split: str, device: torch.device) -> None:
        stored = np.load(paths.lattice() / "idx" / f"{dataset}_{split}.npz")
        labelled = stored["ok"]

        def tensor(key: str, dtype: torch.dtype) -> torch.Tensor:
            return torch.as_tensor(np.ascontiguousarray(stored[key][labelled]), dtype=dtype, device=device)

        self.ids = stored["ids"][labelled]
        self.hkl = tensor("hkl", torch.int8)  # [N, 160, 3]
        self.intensity = tensor("I", torch.float16)  # [N, 160]
        self.count = tensor("n", torch.long)  # [N]
        self.metric = tensor("G", torch.float64)  # [N, 3, 3]
        self.projection = tensor("proj", torch.float32)  # [N, 6, 6]
        self.centring = stored["n_c"][labelled]
        self.device = device

    def __len__(self) -> int:
        return len(self.ids)
