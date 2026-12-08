# __init__.py
"""The Contrastive Linker Encoder and its frozen embeddings.

    checkpoint           Checkpoint of the Contrastive Linker Encoder
    contrastive_heads    Projection heads and temperatures of the contrastive pretraining; not used after pretraining
    embedding_writer     Frozen embeddings of every linker type, as Topology MiDi reads them
    gathered_embeddings  Linker embeddings of the nodes of a batch of Topology MiDi
    geometry_encoder     Geometry branch of the Contrastive Linker Encoder
    graph_encoder        Graph branch of the Contrastive Linker Encoder
    linker_batch         Padded batch of linker types: features of both encoder branches and one 3D view per type
    linker_embeddings    Frozen linker embeddings written by EmbeddingWriter, gathered for the building blocks of a ...
    linker_features      Input features of the Contrastive Linker Encoder for one linker type
    training/            Contrastive pretraining of the linker encoder
"""
