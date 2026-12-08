# init_checkpoint.py
"""Released deCIFer weights as the start of a fine-tuning: the released code offers only `scratch` and `resume`, so a
resume checkpoint is written with the released best weights, a fresh optimiser and iteration 0.

    python -m mofsolver.cli.baselines.decifer.init_checkpoint <out dir> <config.yaml>
"""

import importlib.util
import math
import os
import sys

import torch
from omegaconf import OmegaConf

import __main__
from mofsolver import paths

COMPILED_PREFIX = "_orig_mod."


def plain(value: object) -> object:
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def main() -> None:
    third_party = f"{paths.HOME}/third_party"
    specification = importlib.util.spec_from_file_location("dtrain", f"{third_party}/deCIFer/bin/train.py")
    train = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(train)
    __main__.TrainConfig = train.TrainConfig  # the released checkpoint pickles the dataclass of train.py
    from decifer.decifer_model import Decifer, DeciferConfig

    out_dir, config_path = sys.argv[1], sys.argv[2]
    config = OmegaConf.merge(OmegaConf.structured(train.TrainConfig()), OmegaConf.load(config_path))
    released = torch.load(f"{third_party}/decifer_ckpt/decifer_v1_ckpt.pt", map_location="cpu", weights_only=False)
    model = Decifer(DeciferConfig(**released["model_args"]))
    state = released["best_model_state"] or released["current_model"]
    model.load_state_dict({key.removeprefix(COMPILED_PREFIX): value for key, value in state.items()})
    optimiser = model.configure_optimizers(config.weight_decay, config.learning_rate, (config.beta1, config.beta2))
    os.makedirs(out_dir, exist_ok=True)
    # the released model_args hold OmegaConf nodes typed by the classes of train.py (not picklable here): plain values
    model_args = plain(released["model_args"])
    model_args = {key: plain(value) for key, value in dict(model_args).items()}
    metrics = {"iteration_number": 0, "best_val_loss": torch.tensor(math.inf), "train_losses": [], "val_losses": []}
    metrics |= {"epochs": [], "patience_counter": 0}
    checkpoint = {"model_args": model_args, "current_model": model.state_dict()}
    checkpoint |= {"current_optimizer": optimiser.state_dict(), "training_metrics": metrics}
    checkpoint |= {"best_model_state": None, "best_optimizer_state": None, "local_iteration_number": 0}
    checkpoint |= {"config": OmegaConf.to_container(config, resolve=True)}
    checkpoint["init_note"] = "released deCIFer v1 best weights, fresh optimiser"
    path = os.path.join(out_dir, "ckpt.pt")
    torch.save(checkpoint, path)
    print("wrote", path, sum(p.numel() for p in model.parameters()) / 1e6, "M params")


if __name__ == "__main__":
    main()
