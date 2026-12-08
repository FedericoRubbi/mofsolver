# run.py
"""The released code of PXRDGen (third_party/pxrdgen) without changes to its mathematics: fully connected edges built
without the dense adjacency (same pairs, same order), edge-budget batching (MOFSOLVER_BUDGET: training batches
reshuffled every epoch, validation and test packed in dataset order; the released loaders put 256 structures in one
fully connected batch), TF32 matrix products, the torch.load default of the torch version the code was written for,
and the peak memory of every step (MOFSOLVER_MEMPROF).

    python -m mofsolver.cli.baselines.pxrdgen.run CL|xrd2struc <hydra overrides>     training
    python -m mofsolver.cli.baselines.pxrdgen.run eval <evaluate_flow.py arguments>  sampling
"""

import os
import runpy
import sys

import torch

from mofsolver import paths
from mofsolver.baselines.pxrdgen.compatibility import batch_by_budget, build_edges_sparse, profile_memory

CODE = f"{paths.HOME}/third_party/pxrdgen/src"


def main() -> None:
    stage = sys.argv[1]
    root = f"{CODE}/{'CL' if stage == 'CL' else 'xrd2struc'}"
    sys.path.insert(0, root)
    os.chdir(root)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # torch >= 2.6 loads with weights_only=True; the released code (torch 2.1) loads its own pickled datasets and
    # checkpoints, generated locally: the former default unless the caller chooses (also for Lightning's reload)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    strict = torch.load
    torch.load = lambda *args, **kwargs: strict(*args, **{"weights_only": False, **kwargs})
    datamodule = build_edges_sparse(stage)
    if budget := int(os.environ.get("MOFSOLVER_BUDGET", "0")):
        batch_by_budget(datamodule.XRDDataModule, budget)
    if path := os.environ.get("MOFSOLVER_MEMPROF"):
        profile_memory(stage, path)
    script = f"{root}/scripts/evaluate_flow.py" if stage == "eval" else f"{root}/main.py"
    sys.argv = [script, *sys.argv[2:]]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
