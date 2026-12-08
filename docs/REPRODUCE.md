# Reproduction of the results

The experiments of the thesis were run on two machines, each with one NVIDIA RTX 4090 (24 GB), 24 CPU threads and 32 GB of memory.

## Environments

```bash
conda env create -f environments/mofsolver.yml          # main environment
conda env create -f environments/mace.yml               # uMOF-MH (mace-torch)
conda activate mofsolver && pip install -e .
conda run -n mofsolver-mace pip install -e . --no-deps
export MOFSOLVER_MACE_PYTHON=$(conda run -n mofsolver-mace which python)
```

The locations of data, weights and results are set by `MOFSOLVER_DATA`, `MOFSOLVER_WEIGHTS` and `MOFSOLVER_RESULTS`. The dataset is selected by
`MOFSOLVER_DATASET` (`hmof`, the default, or `fairmof`).

## Level 1: result tables from the per-candidate results

```bash
python -m mofsolver.cli.report.thesis_tables                      # hMOF-100
python -m mofsolver.cli.report.thesis_tables --dataset fairmof    # Fair-MOF
```

Runtime: minutes.

## Level 2: scores from the candidates

The records and the candidates are obtained with `scripts/hmof/01_download.sh`, and the records are converted by the first step of
`scripts/hmof/02_prepare.sh`. Each method is then evaluated with

```bash
MOFSOLVER_RESULTS=/tmp/rescored bash scripts/07_evaluate.sh hmof mofsolver
```

Runtime: hours. The scores are deterministic. The energies require a GPU and are reproducible to approximately 1e-4 eV/atom.

## Level 3: candidates from the weights

```bash
bash scripts/hmof/02_prepare.sh                   # approximately 1 h, CPU
bash scripts/hmof/03_train_linker_encoder.sh      # computes the embeddings only, if the encoder weights are present
bash scripts/hmof/05_lattice.sh prep && bash scripts/hmof/05_lattice.sh pool && bash scripts/hmof/05_lattice.sh cells   # optional: the selected cells are included
bash scripts/hmof/06_sample.sh                    # 5 connectivities x 2 placements per instance, approximately 13 h
bash scripts/07_evaluate.sh hmof reference; bash scripts/07_evaluate.sh hmof mofsolver
```

Sampling is seeded but not bitwise reproducible across machines: connectivities are generally reproduced, placements are not. For fixed points, the
geometric refinement is bitwise reproducible. The resulting rates are expected to agree with those of the thesis within the stated sampling uncertainty
(200 instances).

## Level 4: weights from the data

The models are trained with `03_train_linker_encoder.sh` (approximately 1 h), `04_train_topology_midi.sh` (approximately 25 h) and
`05_lattice.sh prep|train|pool|cells`. The lattice models of the thesis were pretrained on hFair-MOF, which is private. Without these initial weights, the
lattice models are trained from scratch on hMOF-100 and their accuracy differs from the reported values. The final hMOF-100 weights are distributed as
release assets. The error model used in training (`data/hmof/lattice/error_model.json`) is computed by `05_lattice.sh train`; the version used in the thesis is the
release asset `error_model_hmof.json`.

## Compared methods

The upstream commits, patches and commands are listed in [third_party/README.md](../third_party/README.md). Candidate files are evaluated with
`scripts/07_evaluate.sh` and refined against the pattern with `scripts/08_refine_against_pattern.sh`.

## Fair-MOF

The same modules are used with `MOFSOLVER_DATASET=fairmof`. The order of the steps is given in [scripts/fairmof/README.md](../scripts/fairmof/README.md);
access to the data is required.
