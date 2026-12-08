# Numerical verification

The package consolidates the research code of the thesis. It was compared with that code and with its stored outputs;
the results are listed below.

| Check | Reference | Result |
|---|---|---|
| Benchmark tables of Chapter 9 (760 values: lattice, pattern, connectivity, structure, VSUN, connectivity VSUN, refinement, scaling, energy; both datasets) | LaTeX source of the thesis | all equal |
| Table of the lattice candidate sources (validation), test accuracy 85.65 %, 91.8 / 98.2 % (hMOF validation), 94.5 % (hMOF test) | thesis | all equal |
| Ablation table and McNemar p-values (development and test panels) | thesis | all equal |
| Evaluation of the hMOF-100 candidates: 7 methods and the references; raw, relaxed, refined | stored scores | all verdicts equal (RMS values within 2e-8), except the connectivity fields of XtalNet and PXRDGen (see *Connectivity match*) |
| Uniqueness groups and connectivity hashes, hMOF-100 | stored results | identical |
| Evaluation of the Fair-MOF candidates: 7 methods and the references; raw, relaxed, refined | stored scores | all scores and verdicts identical (difference 0). For XtalNet and PXRDGen, 850 to 870 slots per file no longer carry the left-handed-cell note (see *Connectivity match*); no verdict is affected |
| Uniqueness groups and connectivity hashes, Fair-MOF | stored results | identical (same partition for all 5,800 target rows; byte-identical hash files) |
| Topology MiDi: joint samples and placements, hMOF-100 and Fair-MOF weights | research code, same machine and seed | identical (difference 0) |
| Topology MiDi, sequential model, Lattice DDPM, Indexing MDLM, Reflection Transformer: weights after the first training steps, deterministic kernels | research code | identical (difference 0) |
| Reflection Transformer: lists of the 200 targets, deterministic kernels | research code | identical |
| Refinement, re-labelling, edits and proposals: 40,600 candidate cells of the 200 targets | stored results | identical figures of merit |
| Cells selected for the 200 targets | stored results | identical |
| Geometric refinement: 24 instances x 64 starts | stored results | objective difference 0, placed atoms within 1e-6 A |
| Restrained relaxation: 16 structures | stored results | energies within 1.5e-4 eV/atom, atoms within 0.01 A |
| Selection of the hMOF-100 panel | stored panel | identical |
| Preparation of hMOF-100 from the XtalNet release, in a new clone with new environments: records, coarse rows (84,503), linker types, points | stored caches | identical (records compared on a sample) |
| Preparation of conformers and frozen embeddings | stored caches | same list of types; success counts within 3 of 29,474; graph embeddings equal for 29,464 and conformer embeddings for 29,279 of 29,474 types. The SMILES of a type is taken from its first occurrence, which depends on the order of the parallel workers |
| Lattice features of the 200 targets, with a linker table of hMOF-100 linkers only | stored results | reflections identical; 193 of 200 lists identical (deterministic kernels). The remaining 7 targets contain a linker whose RDKit conformers differ: the lattice stage was run with RDKit 2026.3.4, the present environment contains 2026.3.6 |
| End-to-end run in the new clone: 4 instances sampled, relaxed and scored | - | 8 of 8 candidates valid, linkers intact, lattice correct |
| Released lattice weights: lists, Lattice DDPM and re-labelled candidates of the 200 targets | stored results, deterministic kernels | identical |
| Anonymized Fair-MOF scores in `results/` | private scores | all rates equal within 2e-15; all table values unchanged |
| Patches of the compared methods | pinned upstream commits | apply cleanly |

## Version 2.0.0

Version 2.0.0 reorganises the package into layered subpackages and enforces module length, annotation and single-class conventions (`tests/test_code_style.py`, `tests/test_layers.py`). Every subpackage was compared with version 1.0.0 on fixed
inputs; outputs are equal unless a row states otherwise.

| Check | Reference | Result |
|---|---|---|
| Benchmark tables of Chapter 9 (760 values) and the 2,748 stored rates of both datasets, recomputed with version 2.0.0 | LaTeX source of the thesis, stored rates | all equal |
| Re-scoring of every stored candidate file of both datasets (60 files, 112,800 slots) | version 1.0.0 | Fair-MOF: every field equal. hMOF-100: every field equal except the RMS values of one target in each of 7 files (at most 1.7e-8), which depend on the history of the structure matcher cache of the worker processes |
| crystal, linker, evaluation, lattice, topology, placement, relaxation: functions and programs on fixed inputs (CPU, deterministic kernels) | version 1.0.0 | identical, including initial weights, losses, every gradient and the training state of all models |
| Topology MiDi with the Fair-MOF weights: joint samples and placements, same seed, deterministic kernels | version 1.0.0 | identical |
| Released weights | version 1.0.0 files | load unchanged (parameter names converted on reading) |
| Construction of hMOF-100: every program on small copies of the inputs | version 1.0.0 | identical files and records |
| Compared methods: candidate converters, input preparation of PXRDGen, XRDSol, Xrd2MOF and deCIFer, the initial deCIFer checkpoint, both XtalNet samplers | version 1.0.0 | identical, except the XtalNet draws (see below) |
| Fully connected edges of the patched XtalNet and PXRDGen | released code | identical |

GPU computations that are not reproducible between two runs of version 1.0.0 were compared by structure and within the spread of such runs: the training
of the Reflection Transformer, the restrained relaxation (coordinates within 5e-3, FIRE steps within 5 %) and the sampling of XtalNet.

## Connectivity match

Cells with a left-handed basis are mirrored before the coarse graph is constructed, as in the validity and structure match criteria and in the connectivity
tables of the thesis. The stored scores used as reference were computed without this step. Only XtalNet and PXRDGen generate left-handed cells.

## Limitations

* GPU sampling is seeded but not bitwise reproducible. The Reflection Transformer uses kernels without a deterministic implementation; two runs of the research
  code agree on 92 % of the greedy lists. Topology MiDi is reproducible on a single machine, but its placements differ between machines. All
  subsequent steps are reproducible for fixed lists or points.
* No model was trained to completion with this repository. The compared methods were not retrained with it; XtalNet was sampled on three targets.
