# __init__.py
"""Generic neural-network layers and diffusion helpers.

    cached_decoder_layer      Pre-norm transformer decoder layer with an incremental cache of keys and values
    equivariant/              Translation- and rotation-equivariant pieces of the graph transformer
    fourier_features          Sinusoidal features of a scalar at log-spaced frequencies
    gaussian_radial_basis     Expansion of distances in Gaussian radial basis functions
    geometry_attention_layer  Transformer layer over atoms with pair features entering both the attention logits ...
    graph_transformer/        Graph transformer with node, edge, global and coordinate streams (after MiDi)
    masked_pooling            Pooling of atom embeddings over the real atoms of a padded batch
    segments                  Operations on rows grouped into segments (atoms of one linker, slots of one ...
    sigma_schedule            Wrapped-normal variance-exploding diffusion of the fractional coordinates
    transformer_trunk         Pre-norm bidirectional transformer encoder followed by a LayerNorm
    wrapped_normal            Gradient of the log-density of the wrapped normal distribution on the unit torus ...
"""
