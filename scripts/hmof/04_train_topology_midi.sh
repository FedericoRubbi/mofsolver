#!/usr/bin/env bash
# Topology MiDi on hMOF-100 (100,000 steps, about 25 h on one RTX 4090). Further arguments are passed on, e.g. --wandb-mode online.
set -eu
. "$(dirname "$0")/../env.sh"
$PY -m mofsolver.cli.train.topology_midi --layers 12 --dx 256 --de 128 --dy 256 --heads 8 --dropout 0.1 --T 500 --batch-size 64 --pair-budget 80000 \
    --checkpoint-every 10000 --log-every 100 --true-cell --registries $CACHE/registry_train.json,$CACHE/registry_val.json,$CACHE/registry_test.json \
    --ligand-cache $CACHE/ligand_cache.npz --train $CACHE/joint_train.npy --steps 100000 --lr 2e-4 --warmup 2000 --lam 1.0 --shared-frac 0.5 \
    --pos-update se3norm --n-freq 3 --n-rbf 16 --out $RUNS/topology_midi "$@"
cp $RUNS/topology_midi/final.pt $WEIGHTS/topology_midi_hmof.pt
