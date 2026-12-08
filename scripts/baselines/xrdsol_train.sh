#!/usr/bin/env bash
# XRDSol with corrected conditioning (model/decoder=cspnet_cond, xrd_mode=cnn: the pattern is encoded and injected before message
# passing) on the nearest-neighbour graph, with atom-budget batches, 100 epochs.
#   xrdsol_train.sh fairmof_v301_le256 | hmof100
set -u
HERE=$(cd "$(dirname "$0")/../.." && pwd)
export MOFSOLVER_HOME=${MOFSOLVER_HOME:-$HERE} MOFSOLVER_DATA=${MOFSOLVER_DATA:-$HERE/data}
B=$MOFSOLVER_HOME; D0=$MOFSOLVER_DATA/baselines; P=${PY:-python}; mkdir -p $D0/logs
CFG=$1
X=$B/third_party/xrdsol/src; L=$D0/logs
cd "$X" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $P -u xrdsol/run.py data="$CFG" expname="bench-xrdsol-$CFG" \
  logging.wandb.mode=disabled logging.wandb.project=mofsolver logging.wandb_watch.log=null \
  model/decoder=cspnet_cond model.decoder.edge_style=knn data.cost_power=1 data.max_atoms_sq=4000 \
  > "$L/xrdsol_train_$CFG.log" 2>&1
echo "[xrdsol] $(date '+%a %H:%M') exit $? (log $L/xrdsol_train_$CFG.log)"
