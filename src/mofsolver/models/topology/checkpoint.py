# checkpoint.py
"""Checkpoints of the topology models: {"model", "ema", "step", "args", "w_ord", "w_mb", "w_chan"} (plus "optimizer"
while training). Parameter names of version 1.0.0 files are converted on reading."""

from pathlib import Path

import torch

from mofsolver.models.nn.sigma_schedule import SigmaSchedule
from mofsolver.models.training.legacy_names import LegacyNames

from .sequential_model import SequentialModel
from .topology_midi import TopologyMiDi

DECODER = r"^chan_dec\.layers\.(\d+)\."
V1_NAMES = LegacyNames(
    [(DECODER + old, r"channel_decoder.layers.\1." + new) for old, new in (
        ("q", "query"), ("k", "key"), ("v", "value"), ("o", "output"), ("n1", "attention_norm"),
        ("n2", "feed_forward_norm"), ("ff", "feed_forward"),
    )]
    + [(f"^{old}\\.", f"{new}.") for old, new in (
        ("z", "element_embedding"), ("role", "role_embedding"), ("size", "size_projection"),
        ("logK", "channel_count_projection"), ("t", "time_embedding"), ("lattice", "cell_projection"),
        ("conf_att", "conformer_attention"), ("fuse", "linker_fusion"), ("atom", "candidate_projection"),
        ("phi", "channel_message"), ("psi", "occupancy_message"), ("tx", "coordinate_time_embedding"),
        ("rel_emb", "relation_embedding"), ("geo_tok", "geometry_token"),
        ("chan_dec\\.tok", "channel_decoder.token_projection"),
        ("chan_dec\\.ctx", "channel_decoder.context_projection"), ("chan_dec\\.rel", "channel_decoder.relation_bias"),
        ("chan_dec\\.out", "channel_decoder.output"),
    )]
    + [(f"^{old}$", new) for old, new in (
        ("null_geo", "null_geometry"), ("null_vbar", "null_candidate_geometry"), ("null_lig", "null_linker"),
        ("wildcard", "wildcard_feature"),
    )]
)  # fmt: skip


class TopologyCheckpoint:
    @staticmethod
    def read(path: str | Path, device: torch.device | str = "cpu") -> dict:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        for key in ("model", "ema"):
            if key in checkpoint:
                checkpoint[key] = V1_NAMES.state(checkpoint[key])
        return checkpoint

    @classmethod
    def load(
        cls, path: str | Path, kind: str, weights: str, device: torch.device
    ) -> tuple[torch.nn.Module, dict, SigmaSchedule | None]:
        """(the model in evaluation mode, without dropout, the checkpoint, the schedule of the coordinates for
        Topology MiDi); kind 'sequential' or 'joint', weights 'ema' or 'model'."""
        checkpoint = cls.read(path)
        args = checkpoint["args"]
        sizes = {key: args[key] for key in ("dx", "de", "dy", "layers", "heads")}
        common = dict(
            steps=args["T"],
            dropout=0.0,
            geo_dropout=0.0,
            **sizes,
            **{k: checkpoint[k] for k in ("w_ord", "w_chan", "w_mb")},
        )
        schedule = None
        if kind == "sequential":
            model = SequentialModel(donors=True, **common)
        else:
            options = {key: args[key] for key in ("pos_update", "node_head", "n_freq", "n_rbf")}
            model = TopologyMiDi(**common, **options)
            schedule = SigmaSchedule(args["T"], args["sigma_begin"], args["sigma_end"]).to(device)
        model.load_state_dict(checkpoint[weights])
        return model.to(device).eval(), checkpoint, schedule
