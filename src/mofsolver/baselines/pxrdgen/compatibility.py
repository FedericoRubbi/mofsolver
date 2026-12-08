# compatibility.py
"""Patches of the released PXRDGen that leave its mathematics unchanged: fully connected edges built without the dense
adjacency (same pairs, same order), edge-budget batching (training batches reshuffled every epoch, validation and test
packed in dataset order; the released loaders put 256 structures in one fully connected batch), and the peak memory of
every step."""

import torch

from mofsolver.models.training.budget import BudgetBatchSampler, budget_batches

from ..fully_connected_edges import fully_connected_edges


def periodic_edges(num_atoms: torch.Tensor, frac_coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(edges [2, E], wrapped fractional differences of their end points [E, 3])."""
    edges = fully_connected_edges(num_atoms)  # [2, E]
    return edges, (frac_coords[edges[1]] - frac_coords[edges[0]]) % 1.0  # [E, 3]


def build_edges_sparse(stage: str) -> object:
    """Patches the structure encoders (CL) or the flow model; -> the data module of the stage."""
    if stage == "CL":
        from app.data import datamodule
        from app.model import encoder_struc

        for name in dir(encoder_struc):
            encoder = getattr(encoder_struc, name)
            if isinstance(encoder, type) and "gen_edges" in encoder.__dict__:
                encoder.gen_edges = lambda self, num_atoms, frac_coords: periodic_edges(num_atoms, frac_coords)
        return datamodule
    from pxrdgen.data import datamodule
    from pxrdgen.model import cspnet

    cspnet.CSPNet.gen_edges = lambda self, num_atoms, frac_coords, lattices, node2graph: periodic_edges(
        num_atoms, frac_coords
    )
    return datamodule


def batch_by_budget(module: type, budget: int) -> None:
    from torch_geometric.data import DataLoader

    def atoms(dataset: object) -> list[int]:
        return [int(entry["graph_arrays"][4]) for entry in dataset.cached_data]

    def in_order(dataset: object, batch_size: int) -> list[list[int]]:
        counts = atoms(dataset)
        return budget_batches(counts, range(len(counts)), batch_size, budget)

    def train_dataloader(self: object, shuffle: bool = True) -> DataLoader:
        sampler = BudgetBatchSampler(atoms(self.train_dataset), self.batch_size, budget)
        print(f"[mofsolver] budget batching sum N^2 <= {budget}: {len(sampler)} train batches", flush=True)
        return DataLoader(self.train_dataset, batch_sampler=sampler, num_workers=self.num_workers)

    def val_dataloader(self: object, shuffle: bool = False) -> DataLoader:
        batches = in_order(self.val_dataset, self.batch_size)
        return DataLoader(self.val_dataset, batch_sampler=batches, num_workers=self.num_workers)

    def test_dataloader(self: object, shuffle: bool = False) -> DataLoader:
        batches = in_order(self.test_dataset, self.batch_size)
        return DataLoader(self.test_dataset, batch_sampler=batches, num_workers=self.num_workers)

    module.train_dataloader, module.val_dataloader, module.test_dataloader = (
        train_dataloader,
        val_dataloader,
        test_dataloader,
    )


def profile_memory(stage: str, path: str) -> None:
    """main.py imports build_callbacks by name: the patch precedes it."""
    from importlib import import_module

    from mofsolver.baselines.pxrdgen.memory_profile import MemoryProfile

    utils = import_module("app.data.utils" if stage == "CL" else "pxrdgen.data.utils")
    callbacks = utils.build_callbacks
    utils.build_callbacks = lambda configuration: callbacks(configuration) + [MemoryProfile(path)]
