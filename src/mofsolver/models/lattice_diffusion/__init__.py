# __init__.py
"""Lattice DDPM and Indexing MDLM: diffusion over cells and over Miller indices.

    cell_coordinates  Batched torch counterparts of bragg_geometry and cell_metric
    checkpoint        Weights files of the Lattice DDPM and of the Indexing MDLM
    indexing_mdlm     Indexing MDLM (arm D): masked discrete diffusion over the Miller indices of the observed peaks
    lattice_ddpm      Lattice DDPM (arm L): diffusion over the cell, conditioned on the observed peaks
    list_error_model  Error model of the Reflection Transformer's lists, fitted on its validation lists
    peak_batch        Peak lists of B structures as the diffusion models read them
    peak_embedding    Tokens of the observed peaks, shared by the two diffusion models
    proposal_model    A diffusion model over peak lists whose samples are lattice candidates for the candidate scoring
    proposals/        Candidate cells from the Reflection Transformer's lists: edits, re-labellings and proposals
    training/         Training of the diffusion models
"""
