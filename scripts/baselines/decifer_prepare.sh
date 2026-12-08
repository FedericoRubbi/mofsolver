#!/usr/bin/env bash
# Data preparation of deCIFer (bin/prepare_dataset.py --all: preprocessing, Q-space sticks, tokens, HDF5), applied to each split
# separately (--ignore-data-split writes all structures to serialized/test.h5), followed by the dataset directory read by the trainer:
# data/decifer/<ds>/dataset/serialized/{train,val,test}.h5. Executed from /, because the error logger prefixes "./" to the data path.
#   decifer_prepare.sh fairmof|hmof [workers]
set -eu
HERE=$(cd "$(dirname "$0")/../.." && pwd)
export MOFSOLVER_HOME=${MOFSOLVER_HOME:-$HERE} MOFSOLVER_DATA=${MOFSOLVER_DATA:-$HERE/data}
B=$MOFSOLVER_HOME; D0=$MOFSOLVER_DATA/baselines; P=${PY:-python}; mkdir -p $D0/logs
DS=$1; W=${2:-6}
D=$D0/decifer/$DS
cd /
for s in test val train; do
  [ -f $D/$s/prep/serialized/test.h5 ] || nice -n 10 ${DECIFER_PY:-python} $B/third_party/decifer/src/bin/prepare_dataset.py \
      --data-dir $D/$s --name prep --all --num-workers $W --ignore-data-split
  echo "[decifer-prep $DS] $(date '+%a %H:%M') $s done"
done
mkdir -p $D/dataset/serialized
for s in train val test; do ln -sfn $D/$s/prep/serialized/test.h5 $D/dataset/serialized/$s.h5; done
cp $D/train/prep/metadata.json $D/dataset/metadata.json 2>/dev/null || true
echo "[decifer-prep $DS] $(date '+%a %H:%M') DONE"
