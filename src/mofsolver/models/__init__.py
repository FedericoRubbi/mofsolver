# __init__.py
"""The neural models of MOFSolver, with the layers and training helpers they share.

    lattice_diffusion/       Lattice DDPM and Indexing MDLM: diffusion over cells and over Miller indices
    linker_encoder/          The Contrastive Linker Encoder and its frozen embeddings
    nn/                      Generic neural-network layers and diffusion helpers
    reflection_transformer/  The Reflection Transformer: profile encoder, list decoder and generation
    topology/                Topology MiDi and the sequential model: joint denoising of connectivity and points
    training/                Training helpers: schedules, moving averages, precision and batch samplers
"""
