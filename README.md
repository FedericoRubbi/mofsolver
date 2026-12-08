# MOFSolver

Implementation accompanying the thesis *Generative Models for Structure Solution of Metal-Organic Frameworks* (Federico Rubbi, University of Trento).

## Overview

MOFSolver determines the crystal structure of a metal-organic framework from its powder X-ray diffraction pattern and its building blocks (metals,
inorganic atoms, and linkers with their counts). It returns a set of candidate structures ranked by agreement with the pattern. The method comprises four
stages: prediction of the unit cell from the peak positions; joint generation of the connectivity and a coarse placement; construction of the atomic
positions with rigid linkers; and relaxation under restraints that preserve the generated bonds.

| Component | Package | Thesis |
|---|---|---|
| Reflection Transformer, Lattice DDPM, Indexing MDLM | `mofsolver.models.reflection_transformer`, `mofsolver.models.lattice_diffusion` | Ch. 7, Lattice Prediction |
| Refinement of candidate cells, figure of merit, selection | `mofsolver.core.lattice.indexing` | Ch. 7, Refinement and Selection |
| Contrastive Linker Encoder | `mofsolver.models.linker_encoder` | Ch. 7 |
| Topology MiDi: connectivity and placement | `mofsolver.models.topology`, `mofsolver.core.representation.coarse` | Ch. 7 |
| Linker poses, geometric refinement, hydrogen atoms | `mofsolver.assembly.placement` | Ch. 7, From Points to Atoms |
| Restrained relaxation, refinement against the pattern | `mofsolver.assembly.relaxation` | Ch. 7, Ch. 8 |
| Evaluation criteria and rates | `mofsolver.evaluation.metrics`, `mofsolver.evaluation.benchmark` | Ch. 5, Ch. 9, Appendix B |
| Compared methods | `mofsolver.baselines`, `third_party/` | Ch. 8 |

[docs/THESIS_MAP.md](docs/THESIS_MAP.md) maps the equations, sections and tables of the thesis to the corresponding
functions.

## Package structure

The library is organised in six parent packages. Each package imports only the packages listed before it in the
following table; `tests/test_layers.py` enforces this order, including the order of the subpackages within each parent.

| Package | Subpackages | Contents |
|---|---|---|
| `mofsolver.utils` | `io`, `parallel` | Record stores, candidate and result files; worker processes with time limits |
| `mofsolver.core` | `geometry`, `graphs`, `chemistry`, `crystal`, `diffraction`, `lattice`, `representation` | Rigid-body rotations, graph algorithms, elements and linker types, crystal structures and periodic graphs, reflections and powder patterns, lattice mathematics, and the coarse and reflection representations of a MOF |
| `mofsolver.evaluation` | `benchmark`, `metrics` | Datasets, panels and candidate slots; evaluation criteria and rates |
| `mofsolver.models` | `reflection_transformer`, `lattice_diffusion`, `linker_encoder`, `topology`, `nn`, `training` | The neural models, with the network layers and training utilities they share |
| `mofsolver.assembly` | `placement`, `relaxation` | Placement of rigid linkers on predicted points; restrained relaxation and refinement against the pattern |
| `mofsolver.baselines` | `xtalnet`, `pxrdgen`, `xrdsol`, `xrd2mof`, `decifer` | Interfaces to the released code of the compared methods |

Library modules define classes and functions and parse no arguments. The programs are in `mofsolver.cli`, grouped by task: `data` (records,
targets and panels of hMOF-100), `features`, `train`, `predict`, `evaluate`, `report` and `baselines`. Each program is
run as `python -m mofsolver.cli.<group>.<program>`, and its arguments are given in its docstring. The `__init__.py` of
every package lists its modules.

## Repository layout

```
src/mofsolver/         the package
scripts/               shell drivers of the pipeline (hmof/, 07_evaluate.sh, 08_refine_against_pattern.sh) and of the
                       compared methods (baselines/); diagnostic programs (python/diagnostics/)
configs/               sampler settings of the placement stage
panels/                benchmark targets and panels of both datasets
results/               per-candidate scores and energies, and the result tables (results/README.md)
environments/          conda environments
third_party/           pinned upstream commits and patches of the compared methods
docs/                  data, reproduction, numerical verification against the research code, thesis map
tests/                 tests of the package, the result tables and the thesis map
```

## Installation

```bash
conda env create -f environments/mofsolver.yml
conda activate mofsolver
pip install -e .
```

## Reproduction of the results

The benchmark tables of Chapter 9 are computed from the per-candidate results in `results/`:

```bash
python -m mofsolver.cli.report.thesis_tables                      # hMOF-100
python -m mofsolver.cli.report.thesis_tables --dataset fairmof    # Fair-MOF
pytest
```

The levels of reproduction are described in [docs/REPRODUCE.md](docs/REPRODUCE.md). Levels 2 to 4 apply to hMOF-100. Requirements are cumulative.

| Level | Scope | Additional requirements |
|---|---|---|
| 1 | Computation of the result tables, both datasets | none |
| 2 | Evaluation of the candidates of all methods | hMOF-100 records, candidate files |
| 3 | Sampling of MOFSolver candidates | model weights, one 24 GB GPU (approximately 13 h) |
| 4 | Training of the MOFSolver models | approximately 2.5 GPU-days |

## Data availability

Fair-MOF and hFair-MOF are derived from the Cambridge Structural Database and cannot be redistributed. Their structures, diffraction patterns, reference
codes, linkers and candidates are excluded from this repository, as are the models trained for Fair-MOF. Fair-MOF results are provided as numerical
per-candidate values with anonymized targets. The code that processes both datasets is included; the code that constructs
them is maintained separately.

hMOF-100 is publicly available. The weights of all MOFSolver models used on hMOF-100 are distributed as release assets. The lattice models were pretrained
on hFair-MOF; this pretraining cannot be reproduced without access to that dataset. Details are given in [docs/DATA.md](docs/DATA.md).

The scripts that generate the thesis figures are maintained with the LaTeX source of the thesis.

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The compared methods are not redistributed; `third_party/` contains the pinned upstream
commits and the patches applied to them. The uMOF-MH potential is distributed by its authors under CC BY 4.0, and hMOF-100 by the authors of XtalNet.
