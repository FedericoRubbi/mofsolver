# config.py
"""Architecture of a Reflection Transformer, as stored in the `cfg` of its checkpoints together with the training
options."""

from dataclasses import dataclass, fields

SIZES = {
    # width, encoder layers, decoder layers, heads, feed-forward multiple. `small` has 1,088,037 parameters, against
    # 1,081,170 of the regression baseline, so that a comparison reflects the formulation and not the capacity
    "small": (96, 3, 3, 4, 2.0),
    "medium": (256, 5, 6, 8, 3.0),
    "large": (448, 6, 10, 8, 4.0),  # 47.8 M parameters
}


@dataclass
class TransformerConfig:
    d_model: int
    enc_layers: int
    dec_layers: int
    heads: int
    ffn_mult: float
    dropout: float = 0.1
    cond_drop: float = 0.25
    use_lig: bool = True
    aux_lattice: bool = False
    lig_enc: str = "tensor_tf"
    geom: str = "stochastic"
    geom_noise: float = 0.10
    max_refl: int = 128

    @classmethod
    def of(cls, values: dict) -> "TransformerConfig":
        """The architecture fields of a checkpoint's cfg (training options are ignored)."""
        return cls(**{field.name: values[field.name] for field in fields(cls) if field.name in values})

    def feedforward(self) -> int:
        return int(self.d_model * self.ffn_mult)
