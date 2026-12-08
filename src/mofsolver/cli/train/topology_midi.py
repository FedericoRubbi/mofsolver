# topology_midi.py
"""Training of Topology MiDi (scripts/hmof/04_train_topology_midi.sh has the settings of the thesis).

python -m mofsolver.cli.train.topology_midi --train cache/joint_train.npy --out runs/topology_midi --steps 100000 \\
    --true-cell
"""

import json
import random
from pathlib import Path

import numpy as np
import torch

from mofsolver.models.nn.sigma_schedule import SigmaSchedule
from mofsolver.models.topology.data.joint_batch import joint_batch
from mofsolver.models.topology.topology_midi import TopologyMiDi
from mofsolver.models.topology.training.midi_step import MidiStep
from mofsolver.models.topology.training.trainer import TopologyTrainer

from .topology_options import training_data, training_parser, wandb_run


def parse() -> object:
    parser = training_parser(__doc__.splitlines()[0], "cache/joint_train.npy")
    parser.add_argument("--lam", type=float, default=1.0, help="weight of the coordinate term")
    parser.add_argument("--shared-frac", type=float, default=0.5, help="fraction of the batch with one clock")
    parser.add_argument("--pos-update", default="se3norm", choices=["se3norm", "gain", "frozen"])
    parser.add_argument("--node-head", action="store_true")
    parser.add_argument("--n-freq", type=int, default=3)
    parser.add_argument("--n-rbf", type=int, default=16)
    parser.add_argument("--sigma-begin", type=float, default=0.005)
    parser.add_argument("--sigma-end", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    options = parse()
    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    device = torch.device(options.device)
    data = training_data(options, donors=True)
    print(json.dumps(data.summary()), flush=True)
    w_ord, w_mb, w_chan = data.weights
    sizes = {
        key: getattr(options, key)
        for key in (
            "dx",
            "de",
            "dy",
            "layers",
            "heads",
            "dropout",
            "geo_dropout",
            "pos_update",
            "node_head",
            "n_freq",
            "n_rbf",
        )
    }
    model = TopologyMiDi(steps=options.T, w_ord=w_ord, w_chan=w_chan, w_mb=w_mb, **sizes).to(device)
    schedule = SigmaSchedule(options.T, options.sigma_begin, options.sigma_end).to(device)

    def collate(rows: list[dict]) -> object:
        return joint_batch(rows, data.embeddings.row_of, data.relations)

    trainer = TopologyTrainer(model, data, options, lambda row: len(row["pts"]) ** 2, collate)

    step = MidiStep(model, schedule, data, options.T, options.shared_frac, options.w_aux, options.lam, device)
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
