# sequential_model.py
"""Training of the sequential model of the ablation (connectivity only).

python -m mofsolver.cli.train.sequential_model --train cache/train.npy --out runs/sequential --true-cell
"""

import json
import random
from pathlib import Path

import numpy as np
import torch

from mofsolver.models.topology.data.coarse_batch import CoarseBatch
from mofsolver.models.topology.sequential_model import SequentialModel
from mofsolver.models.topology.training.sequential_step import SequentialStep
from mofsolver.models.topology.training.trainer import TopologyTrainer

from .topology_options import training_data, training_parser, wandb_run


def main() -> None:
    parser = training_parser(__doc__.splitlines()[0], "cache/train.npy")
    parser.add_argument("--donors", choices=["on", "off"], default="on", help="off: metal-block pairs without channels")
    parser.add_argument("--budget-channels", action="store_true", help="count the channel entries in the pair budget")
    options = parser.parse_args()
    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    device, donors = torch.device(options.device), options.donors == "on"
    data = training_data(options, donors)
    print(json.dumps(data.summary()), flush=True)
    w_ord, w_mb, w_chan = data.weights
    sizes = {key: getattr(options, key) for key in ("dx", "de", "dy", "layers", "heads", "dropout", "geo_dropout")}
    model = SequentialModel(steps=options.T, donors=donors, w_ord=w_ord, w_chan=w_chan, w_mb=w_mb, **sizes).to(device)

    def collate(rows: list[dict]) -> CoarseBatch:
        return CoarseBatch.of(rows, data.embeddings.row_of, donors, data.relations)

    def cost(row: dict) -> int:
        return SequentialStep.cost(row, donors, options.budget_channels)

    trainer = TopologyTrainer(model, data, options, cost, collate)

    step = SequentialStep(model, data, options.T, options.w_aux, device)
    Path(options.out).mkdir(parents=True, exist_ok=True)
    config = dict(
        vars(options), n_params=sum(q.numel() for q in model.parameters()), w_ord=w_ord, w_mb=w_mb, w_chan=w_chan
    )
    (Path(options.out) / "config.json").write_text(json.dumps(config, indent=2))
    run = wandb_run(options, trainer.start)
    trainer.train(step, run)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
