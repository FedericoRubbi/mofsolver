# checkpoint.py
"""Weights files of the Lattice DDPM and of the Indexing MDLM: {"state", "cfg", "step", "probe"}, plus the optimiser,
schedule and random states in a training checkpoint. Parameter names of version 1.0.0 files are converted on reading."""

from pathlib import Path

import torch

from mofsolver.models.training.legacy_names import LegacyNames

from .indexing_mdlm import IndexingMDLM
from .lattice_ddpm import LatticeDDPM
from .proposal_model import ProposalModel

V1_NAMES = LegacyNames(
    [
        (r"^embed\.inp\.", "peak_embedding.feature_mlp."),
        (r"^embed\.i_emb\.", "peak_embedding.intensity_embedding."),
        (r"^embed\.rank\.", "peak_embedding.rank_embedding."),
        (r"^lab\.", "label_embeddings."),
        (r"^heads\.", "label_heads."),
        (r"^trunk\.enc\.", "trunk.encoder."),
        (r"^y_in\.", "cell_projection."),
        (r"^t_in\.", "time_projection."),
        (r"^lat_tok$", "cell_token"),
        (r"^out\.", "velocity_head."),
        (r"^y_mean$", "target_mean"),
        (r"^y_std$", "target_std"),
    ]
)


class DiffusionCheckpoint:
    @staticmethod
    def build(config: dict, target_statistics: dict | None = None) -> ProposalModel:
        """The model of a configuration (arm, d, layers, heads, dropout); arm L takes the statistics of its targets."""
        size = {"width": config["d"], **{key: config[key] for key in ("layers", "heads", "dropout")}}
        if config["arm"] == "D":
            return IndexingMDLM(**size)
        return LatticeDDPM(**size, **(target_statistics or {}))

    @staticmethod
    def read(path: str | Path, device: torch.device) -> dict:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        checkpoint["state"] = V1_NAMES.state(checkpoint["state"])
        return checkpoint

    @staticmethod
    def target_statistics(state: dict) -> dict[str, torch.Tensor]:
        return {key: state[key].cpu() for key in ("target_mean", "target_std")}

    @classmethod
    def load(cls, path: str | Path, device: torch.device) -> tuple[ProposalModel, dict]:
        """The model of a weights file, in evaluation mode on the device, and the file's contents."""
        checkpoint = cls.read(path, device)
        statistics = cls.target_statistics(checkpoint["state"]) if checkpoint["cfg"]["arm"] == "L" else None
        model = cls.build(checkpoint["cfg"], statistics).to(device)
        model.load_state_dict(checkpoint["state"])
        return model.eval(), checkpoint

    @classmethod
    def initial(cls, init: str, arm: str, config: dict, metric: torch.Tensor, device: torch.device) -> ProposalModel:
        """The model of the configuration, with the weights of `init` when given; arm L standardises its targets with
        the statistics of `init` or else of the training metrics."""
        initial = cls.read(init, device) if init else None
        statistics = None
        if arm == "L" and initial:
            statistics = cls.target_statistics(initial["state"])
        elif arm == "L":
            statistics = LatticeDDPM.target_statistics(metric)
        model = cls.build(config, statistics).to(device)
        if initial:
            model.load_state_dict(initial["state"])
        return model
