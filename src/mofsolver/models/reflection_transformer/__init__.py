# __init__.py
"""The Reflection Transformer: profile encoder, list decoder and generation.

    checkpoint        Weights files of the Reflection Transformer
    config            Architecture of a Reflection Transformer, as stored in the `cfg` of its checkpoints together ...
    data/             Features and splits the Reflection Transformer reads
    evaluation/       Accuracy of generated reflection lists
    linker_branch     The linker token of a structure: its linkers encoded one by one, pooled, projected to the ...
    linker_encoders/  Encoders of the linker branch of the Reflection Transformer
    list_decoder      Causal decoder over the flattened (record, field) stream of a reflection list
    list_generation   Autoregressive generation of reflection lists, greedy or sampled, with cached keys and values
    model             Reflection Transformer: transformer encoder over patches of the profile plus one linker ...
    patch_encoder     The profile as a sequence of patches of 16 grid points, with an optional conditioning token ...
    training/         Training of the Reflection Transformer
"""
