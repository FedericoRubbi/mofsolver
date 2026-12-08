# checkpoint.py
"""Checkpoint of the Contrastive Linker Encoder; checkpoints of version 1.0.0 are converted on loading."""

from pathlib import Path

import torch

from mofsolver.models.training.legacy_names import LegacyNames

from .contrastive_heads import ContrastiveHeads
from .geometry_encoder import GeometryEncoder
from .graph_encoder import GraphEncoder

# version 1.0.0 parameter names -> current names, per model
V1_NAMES = {
    "graph_encoder": LegacyNames(
        [
            (r"^emb\.", "embeddings."),
            (r"^inp\.", "input_projection."),
            (r"^eps$", "gin_epsilon"),
            (r"^mlps\.", "gin_mlps."),
            (r"^vn\.", "virtual_node_mlps."),
            (r"^att\.", "pooling.score."),
            (r"^desc\.", "descriptor_mlp."),
            (r"^out\.", "output_mlp."),
        ]
    ),
    "geometry_encoder": LegacyNames(
        [
            (r"^z\.", "element_embedding."),
            (r"^rbf\.centers$", "radial_basis.centres"),
            (r"^pair_z\.", "element_pair_projection."),
            (r"^att\.", "pooling.score."),
            (r"^shape\.", "shape_mlp."),
            (r"^out\.", "output_mlp."),
            (r"\.q\.", ".query."),
            (r"\.k\.", ".key."),
            (r"\.v\.", ".value."),
            (r"\.pair_val\.", ".pair_value."),
            (r"\.o\.", ".output."),
            (r"\.n1\.", ".attention_norm."),
            (r"\.n2\.", ".feed_forward_norm."),
            (r"\.ff\.", ".feed_forward."),
        ]
    ),
    "heads": LegacyNames(
        [
            (r"^p2\.", "graph_projection."),
            (r"^p3\.", "geometry_projection."),
            (r"^q2\.", "graph_atom_projection."),
            (r"^q3\.", "geometry_atom_projection."),
            (r"^geo\.", "distance_regression."),
            (r"^log_tau$", "log_temperature"),
            (r"^log_tau_atom$", "log_atom_temperature"),
        ]
    ),
}
V1_MODEL_KEYS = {"enc2": "graph_encoder", "enc3": "geometry_encoder", "heads": "heads"}


class EncoderCheckpoint:
    def __init__(
        self, graph_encoder: GraphEncoder, geometry_encoder: GeometryEncoder, heads: ContrastiveHeads | None = None
    ) -> None:
        self.models = {"graph_encoder": graph_encoder, "geometry_encoder": geometry_encoder, "heads": heads}

    def save(self, path: str | Path, **metadata: object) -> None:
        states = {name: model.state_dict() for name, model in self.models.items() if model is not None}
        torch.save(dict(states, **metadata), path)

    def load(self, path: str | Path, device: str | torch.device = "cpu") -> dict:
        """Loads the weights of the models present; returns the metadata of the checkpoint."""
        checkpoint = self.converted(torch.load(path, map_location=device, weights_only=False))
        for name, model in self.models.items():
            if model is not None:
                model.load_state_dict(checkpoint[name])
        return {key: value for key, value in checkpoint.items() if key not in self.models}

    @staticmethod
    def converted(checkpoint: dict) -> dict:
        """A version 1.0.0 checkpoint ({'enc2', 'enc3', 'heads', ...}) with current model and parameter names."""
        if "enc2" not in checkpoint:
            return checkpoint
        converted = {}
        for key, value in checkpoint.items():
            if key in V1_MODEL_KEYS:
                model = V1_MODEL_KEYS[key]
                value = V1_NAMES[model].state(value)
                key = model
            converted[key] = value
        return converted
