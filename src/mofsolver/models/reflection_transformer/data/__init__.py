# __init__.py
"""Features and splits the Reflection Transformer reads.

    feature_assembly      Third stage of the featuriser: per set and split, the sticks (stick/<set>_<split>.npz ...
    feature_shards        First stage of the featuriser: the sticks and the linker SMILES of the records of one ...
    linker_conformers     Conformers, rotatable torsions and Morgan fingerprint of one linker type (RDKit)
    linker_geometry       Atoms of the linkers of a batch of structures, packed segment by segment
    linker_table          Conformers of every linker type (lig/linkers.npz) and the atoms each rotatable torsion ...
    linker_table_builder  Second stage of the featuriser: the linker table (lig/linkers.npz, lig/branches.npz) of ...
    pack_reflections      Sticks of a large set packed without padding
    pattern_batch         Patterns of B structures with their linker slots and, for training, their reflections
    pattern_split         One split resident on the device
    record_linkers        Linkers of a record (mofstructure)
    torsion_branches      The atoms each rotatable torsion of a linker moves
"""
