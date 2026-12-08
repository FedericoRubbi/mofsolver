# __init__.py
"""Losses and training of the topology models.

    connectivity_loss  Connectivity loss of the sequential model
    midi_block_cost    Cost of the blocks of a structure in the joint loss
    midi_loss          Joint loss of Topology MiDi: the connectivity loss plus lam times the mean squared error of ...
    midi_step          One training step of Topology MiDi
    relabelled_loss    Pieces of the connectivity losses, which take the minimum over the legal relabellings of a ...
    sequential_step    One training step of the sequential model (the ablation)
    trainer            Training loop shared by Topology MiDi and the sequential model
"""
