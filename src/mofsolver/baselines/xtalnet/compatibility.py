# compatibility.py
"""Fixes of the released XtalNet for current versions of torch, and options that leave its mathematics unchanged: the
patches the compared XtalNet was trained with.

The gradient-norm logging hooks of CSPDiffusion and CPCPModule unpack the (device, dtype) groups of
`_group_tensors_by_device_and_dtype` as `[grads]`, which raises "too many values to unpack" at the first optimiser step
with current torch; they only write logs and are removed. A checkpoint of a previous stage holds the hydra
configuration besides the tensors, which torch >= 2.6 refuses with weights_only=True; the load is repeated with
weights_only=False. The fully connected edge lists of the decoder and of the CPCP encoder are built without the dense
block-diagonal adjacency (same pairs, same order). Matrix products use TF32.
"""

import contextlib
import math
import os
import pickle
import sys

import torch

from mofsolver import paths
from mofsolver.baselines.fully_connected_edges import fully_connected_edges
from mofsolver.models.training.budget import BudgetBatchSampler

XTALNET = f"{paths.HOME}/third_party/xtalnet/src"
DECODERS = ("CSPPXRDNet", "CSPPXRDAddNet")
if XTALNET not in sys.path:
    sys.path.insert(0, XTALNET)


def fully_connected(num_atoms: torch.Tensor, frac_coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(edges [2, E], fractional differences of their end points [E, 3])."""
    edges = fully_connected_edges(num_atoms)  # [2, E]
    return edges, frac_coords[edges[1]] - frac_coords[edges[0]]  # [E, 3]


def remove_gradient_norm_logging() -> None:
    from xtalnet.pl_modules import ccsg_module, cpcp_module

    def skip(self: object, optimizer: object) -> None:
        return None

    ccsg_module.CSPDiffusion.on_before_optimizer_step = skip
    cpcp_module.CPCPModule.on_before_optimizer_step = skip


def build_decoder_edges_sparse() -> None:
    from xtalnet.pl_modules import cspnet_ccsg

    released = {name: getattr(cspnet_ccsg, name).gen_edges for name in DECODERS if hasattr(cspnet_ccsg, name)}

    def gen_edges(
        self: object, num_atoms: torch.Tensor, frac_coords: torch.Tensor, lattices: torch.Tensor, node2graph: object
    ) -> tuple:
        if self.edge_style == "fc":
            return fully_connected(num_atoms, frac_coords)
        return released[type(self).__name__](self, num_atoms, frac_coords, lattices, node2graph)

    for name in released:
        getattr(cspnet_ccsg, name).gen_edges = gen_edges


def build_encoder_edges_sparse() -> None:
    """The CPCP encoder takes (num_atoms, frac_coords) and has fully connected edges only."""
    from xtalnet.pl_modules import cpcp_module

    def gen_edges(self: object, num_atoms: torch.Tensor, frac_coords: torch.Tensor) -> tuple:
        if self.edge_style != "fc":
            raise ValueError(f"CSPCPCPNet supports only 'fc', got {self.edge_style}")
        return fully_connected(num_atoms, frac_coords)

    cpcp_module.CSPCPCPNet.gen_edges = gen_edges


def retry_pickled_loads() -> None:
    """torch.load repeated with weights_only=False when the strict load fails (for locally written files). Lightning
    passes an open stream, partly read by the failed attempt: it is rewound first."""
    strict = torch.load

    def load(source: object, *args: object, **kwargs: object) -> object:
        try:
            return strict(source, *args, **kwargs)
        except Exception as error:
            if "weights_only" not in str(error).lower() and not isinstance(error, pickle.UnpicklingError):
                raise
            kwargs["weights_only"] = False
            if hasattr(source, "seek"):
                with contextlib.suppress(Exception):  # a stream that cannot seek is read on
                    source.seek(0)
            print(f"[torch.load] retrying {os.path.basename(str(source))} with weights_only=False", flush=True)
            return strict(source, *args, **kwargs)

    torch.load = load


def enable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def apply() -> None:
    """The patches in the order the compared runs applied them."""
    retry_pickled_loads()
    remove_gradient_norm_logging()
    build_decoder_edges_sparse()
    build_encoder_edges_sparse()
    enable_tf32()


def batch_training_split(budget: int) -> None:
    """Edge-budget batching of the training split (the validation and test loaders are the released ones)."""
    from torch_geometric.loader import DataLoader
    from xtalnet.pl_data import datamodule

    def train_dataloader(self: object, shuffle: bool = True) -> DataLoader:
        atoms = [record["atoms_num"] for record in self.train_dataset.cached_data]
        sampler = BudgetBatchSampler(atoms, self.batch_size.train, budget)
        fixed = math.ceil(len(atoms) / self.batch_size.train)
        print(
            f"[mofsolver] budget batching: sum N^2 <= {budget}, {len(sampler)} batches/epoch (fixed batch "
            f"{self.batch_size.train} would give {fixed})",
            flush=True,
        )
        return DataLoader(
            self.train_dataset,
            batch_sampler=sampler,
            num_workers=self.num_workers.train,
            worker_init_fn=datamodule.worker_init_fn,
            follow_batch=["peak_x"],
        )

    datamodule.CrystDataModule.train_dataloader = train_dataloader


def profile_memory(path: str) -> None:
    from xtalnet import run as released

    from .memory_profile import MemoryProfile

    callbacks = released.build_callbacks
    released.build_callbacks = lambda configuration: callbacks(configuration) + [MemoryProfile(path)]
