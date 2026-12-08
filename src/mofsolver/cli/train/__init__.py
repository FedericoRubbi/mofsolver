# __init__.py
"""Training programs.

    error_model             Error model of the Reflection Transformer, fitted on its validation lists
    lattice_diffusion       Training of the Lattice DDPM (--arm L) and of the Indexing MDLM (--arm D)
    linker_encoder          Contrastive pretraining of the linker encoder (30,000 steps), with retrieval, probes ...
    reflection_transformer  Training of the Reflection Transformer
    sequential_model        Training of the sequential model of the ablation (connectivity only)
    topology_midi           Training of Topology MiDi (scripts/hmof/04_train_topology_midi.sh has the settings of ...
    topology_options        Command-line options shared by the two topology trainings
"""
