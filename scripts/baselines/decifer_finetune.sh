#!/usr/bin/env bash
# Fine-tuning of deCIFer on one dataset, from the released best weights (mofsolver.cli.baselines.decifer.init_checkpoint; new AdamW state, iteration 0),
# with the released bin/train.py, unmodified. Architecture, context (3,076), pattern augmentation (FWHM 0.001-0.10, noise 0.001-0.05)
# and loss are those of the release. Schedule: peak learning rate 1e-4 (released value for training from scratch: 1e-3), 50 warm-up iterations, cosine decay to
# 1e-6, 8 CIFs x 16 accumulation steps = 128 CIFs per iteration. A micro-batch contains at most batch_size rows of 3,076 tokens, approximately 2.25 GiB each with
# decifer.patch (8 rows: 18.1 GiB peak). Validation every 100 iterations (50 batches); early stopping after 5 evaluations without
# improvement; the weights with the best validation loss are kept.
#   decifer_finetune.sh fairmof|hmof <epochs>      (requires an idle GPU)
set -eu
HERE=$(cd "$(dirname "$0")/../.." && pwd)
export MOFSOLVER_HOME=${MOFSOLVER_HOME:-$HERE} MOFSOLVER_DATA=${MOFSOLVER_DATA:-$HERE/data}
B=$MOFSOLVER_HOME; D0=$MOFSOLVER_DATA/baselines; P=${PY:-python}; mkdir -p $D0/logs
DS=$1; EP=$2
T=$B/third_party; D=$D0/decifer/$DS/dataset; O=$D0/runs/decifer/ft_$DS; PY=${DECIFER_PY:-python}
N=$($PY -c "import h5py; f = h5py.File('$D/serialized/train.h5', 'r'); print(len(f['cif_name']))")
IT=$(( (N * EP + 127) / 128 ))
mkdir -p $O
cat > $O/config.yaml <<EOF
out_dir: '$O'
init_from: 'resume'
dataset: '$D'
device: 'cuda'
dtype: 'bfloat16'
always_save_checkpoint: True
validate: True
eval_interval: 100
eval_iters_train: 50
eval_iters_val: 50
log_interval: 10
batch_size: 8
gradient_accumulation_steps: 16
block_size: 3076
n_layer: 8
n_head: 8
n_embd: 512
dropout: 0.0
learning_rate: 1e-4
min_lr: 1e-6
warmup_iters: 50
max_iters: $IT
lr_decay_iters: $IT
beta2: 0.99
early_stopping_patience: 5
fwhm_range_min: 0.001
fwhm_range_max: 0.10
noise_range_min: 0.001
noise_range_max: 0.05
condition: True
boundary_masking: True
EOF
echo "[decifer-ft $DS] $(date '+%a %H:%M') $N train CIFs x $EP epochs = $IT iterations"
[ -f $O/ckpt.pt ] || $PY -m mofsolver.cli.baselines.decifer.init_checkpoint $O $O/config.yaml
cd $T/decifer/src && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$T/decifer/src $PY bin/train.py --config $O/config.yaml > $O/train.log 2>&1
echo "[decifer-ft $DS] $(date '+%a %H:%M') exit $?"
