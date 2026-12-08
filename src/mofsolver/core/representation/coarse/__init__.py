# __init__.py
"""The coarse representation: metals, inorganic atoms, linker blocks and donor points.

    audit                Summary of a cache of coarse rows
    blocks               The block nodes of a coarse structure
    cache                Coarse rows of chunks of records (a worker task of build_coarse), with the linker types ...
    cache_builder        Coarse rows of one split (at most `max_atoms` atoms), sorted by the hash of their sample ...
    candidate_relations  Relation classes [K, K] between the candidate donors of every linker type ...
    cell_geometry        The cell of a structure as the models read it
    contacts             Coarse adjacency, the metal-block channels and the masks of the pairs the denoiser may change
    donor_points         Points of a structure: explicit atoms, the heavy-atom centroid of every block, and its ...
    relabelling          Legal relabellings of a structure
    roles                Roles of the nodes of a coarse structure and the classes of the candidate-donor relations
    row                  Coarse representation of a structure
"""
