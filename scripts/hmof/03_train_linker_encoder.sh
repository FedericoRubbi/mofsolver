#!/usr/bin/env bash
# Contrastive Linker Encoder on the linker types of the hMOF-100 training split (30,000 steps, about 1 h), then the frozen embeddings of every type.
set -eu
. "$(dirname "$0")/../env.sh"
REG=$CACHE/registry_train.json,$CACHE/registry_val.json,$CACHE/registry_test.json
[ -f $WEIGHTS/linker_encoder_hmof.pt ] || { $PY -m mofsolver.cli.train.linker_encoder --registries $CACHE/registry_train.json --rows $CACHE/train.npy \
    --conformers $CACHE/conformers.npz --out $RUNS/linker_encoder; cp $RUNS/linker_encoder/encoder.pt $WEIGHTS/linker_encoder_hmof.pt; }
[ -f $CACHE/ligand_cache.npz ] || $PY -m mofsolver.cli.features.build_embeddings --encoder $WEIGHTS/linker_encoder_hmof.pt --registries $REG \
    --conformers $CACHE/conformers.npz --out $CACHE/ligand_cache.npz
log "done"
