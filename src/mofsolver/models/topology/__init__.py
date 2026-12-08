# __init__.py
"""Topology MiDi and the sequential model: joint denoising of connectivity and points.

    channel_attention_layer  Post-norm self-attention layer over the K channel ranks of a metal-block pair, with an ...
    channel_decoder          Logits of the channels of every metal-block pair
    checkpoint               Checkpoints of the topology models
    connectivity_diffusion   Absorbing diffusion of the connectivity
    connectivity_reveal      The reverse process of the connectivity
    data/                    Batches and rows the topology models read
    denoiser_inputs          Inputs of the connectivity denoisers
    sampling/                Sampling of the topology models: joint, placement and sequential modes over a panel
    sequential_model         The connectivity denoiser of the ablation (the sequential model)
    topology_midi            Topology MiDi: the joint denoiser of the coarse connectivity and of the points (coarse ...
    training/                Losses and training of the topology models
"""
