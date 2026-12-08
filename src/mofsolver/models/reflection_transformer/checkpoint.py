# checkpoint.py
"""Weights files of the Reflection Transformer: {"state", "cfg"} (the training options, with the architecture), plus the
optimiser, schedule, best state and random states in a training checkpoint. Parameter names of version 1.0.0 files are
converted on reading."""

from pathlib import Path

import torch

from mofsolver.models.training.legacy_names import LegacyNames

from .config import TransformerConfig
from .model import ReflectionTransformer

BLOCK, LAYER = r"^lig\.enc\.blocks\.(\d+)\.", r"^dec\.layers\.(\d+)\."
NEW_BLOCK, NEW_LAYER = r"linker_branch.encoder.blocks.\1.", r"decoder.layers.\1."
V1_NAMES = LegacyNames(
    [(BLOCK + old, NEW_BLOCK + new) for old, new in (
        (r"centers$", "radial_centres"), (r"q\.", "query."), (r"k\.", "key."), (r"val\.", "value."),
        (r"rbf\.", "radial_projection."), (r"gate_v\.", "vector_gate."), (r"gate_t\.", "tensor_gate."),
        (r"inv\.", "invariant_projection."), (r"mlp\.", "mlp."), (r"norm\.", "norm."),
    )]
    + [(LAYER + old, NEW_LAYER + new) for old, new in (
        (r"ln1\.", "self_attention_norm."), (r"ln2\.", "cross_attention_norm."), (r"ln3\.", "feed_forward_norm."),
        (r"wq\.", "query."), (r"wk\.", "key."), (r"wv\.", "value."), (r"wo\.", "output."), (r"cq\.", "cross_query."),
        (r"co\.", "cross_output."), (r"ckv\.", "cross_key_value."), (r"ff\.", "feed_forward."),
    )]
    + [
        (r"^lig\.enc\.embed\.emb\.", "linker_branch.encoder.atom_embedding.element_embedding."),
        (r"^lig\.enc\.v_init\.", "linker_branch.encoder.vector_init."),
        (r"^lig\.enc\.edge\.", "linker_branch.encoder.edge_mlps."),
        (r"^lig\.enc\.node\.", "linker_branch.encoder.node_mlps."),
        (r"^lig\.enc\.coord\.", "linker_branch.encoder.coordinate_mlps."),
        (r"^lig\.enc\.out\.", "linker_branch.encoder.readout."),
        (r"^lig\.mlp\.", "linker_branch.projection."),
        (r"^lig\.null$", "linker_branch.null_token"),
        (r"^enc\.embed\.", "patch_encoder.patch_projection."),
        (r"^enc\.pos$", "patch_encoder.positions"),
        (r"^enc\.enc\.", "patch_encoder.trunk.encoder."),
        (r"^enc\.norm\.", "patch_encoder.trunk.norm."),
        (r"^dec\.bos$", "decoder.start_token"),
        (r"^dec\.emb\.", "decoder.column_embeddings."),
        (r"^dec\.pos$", "decoder.positions"),
        (r"^dec\.field$", "decoder.field_embeddings"),
        (r"^dec\.norm\.", "decoder.norm."),
        (r"^dec\.heads\.", "decoder.column_heads."),
        (r"^aux\.", "lattice_head."),
    ]
)  # fmt: skip


class TransformerCheckpoint:
    @staticmethod
    def read(path: str | Path, device: torch.device) -> dict:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        checkpoint["state"] = V1_NAMES.state(checkpoint["state"])
        if isinstance(checkpoint.get("best"), dict) and checkpoint["best"].get("state") is not None:
            checkpoint["best"]["state"] = V1_NAMES.state(checkpoint["best"]["state"])
        return checkpoint

    @classmethod
    def load(cls, path: str | Path, device: torch.device) -> tuple[ReflectionTransformer, dict]:
        """The model of a weights file, in evaluation mode on the device, and the file's contents."""
        checkpoint = cls.read(path, device)
        model = ReflectionTransformer(TransformerConfig.of(checkpoint["cfg"])).to(device)
        model.load_state_dict(checkpoint["state"])
        return model.eval(), checkpoint
