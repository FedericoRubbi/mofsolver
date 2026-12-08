#!/usr/bin/env bash
# XtalNet (released code), trained on the Fair-MOF training structures with at most 256 atoms.
#   CPCP (from scratch) -> CCSG (pretrained = the CPCP checkpoint with the best val_loss, encoder frozen).
# Executed through mofsolver.cli.baselines.xtalnet.run (compatibility patches, unchanged mathematics) with edge-budget batching:
# the probe of each stage measures peak memory as a function of sum(N^2), and the budget is fitted for a peak of 20.5 GiB.
# Recipe: hMOF-400 commands of the upstream README on one GPU (per-GPU batch 8 / 4), bf16-mixed autocast (fully connected graphs of several
# structures of approximately 250 atoms in one batch are close to the 24 GB limit in fp32). The number of epochs of each stage is set by a
# throughput probe, such that the released per-epoch cosine schedule ends within the time budget of the stage
# (CPCP 1,200 min, CCSG 4,260 min; 91 GPU-h in total); the warm-up is that of the recipe, 5 % (20 of 400 epochs).
#   xtalnet_train.sh [from]      from = cpcp (default) | ccsg
set -u
HERE=$(cd "$(dirname "$0")/../.." && pwd)
export MOFSOLVER_HOME=${MOFSOLVER_HOME:-$HERE} MOFSOLVER_DATA=${MOFSOLVER_DATA:-$HERE/data}
B=$MOFSOLVER_HOME; D0=$MOFSOLVER_DATA/baselines; P=${PY:-python}; mkdir -p $D0/logs
FROM=${1:-cpcp}
X=$B/third_party/xtalnet/src; H=$D0/runs/xtalnet/hydra/singlerun     # HYDRA_JOBS of XtalNet's .env
L=$D0/logs/xtalnet; mkdir -p "$L"
GPU=${GPU:-0}
PREC=bf16-mixed
CPCP_MIN=${CPCP_MIN:-1200}; CCSG_MIN=${CCSG_MIN:-4260}

common () {  # shared Hydra overrides
  echo "data=fairmof_v301_le256 train.pl_trainer.precision=$PREC +train.pl_trainer.enable_progress_bar=false" \
       "logging.wandb.mode=disabled logging.wandb.project=mofsolver logging.wandb_watch.log=null"
}
cpcp_args () {
  echo "model=cpcp model.freeze_pxrd_encoder=false model.pxrd_encoder.max_seq_len=2048" \
       "data.datamodule.batch_size.train=8 optim.optimizer.lr=2e-4 optim.optimizer.betas=[0.9,0.99]" \
       "optim.optimizer.eps=1e-6 optim.optimizer.weight_decay=1e-4 data.pretrained=''"
}
ccsg_args () {  # $1 = CPCP checkpoint
  echo "model=ccsg model.freeze_pxrd_encoder=true model.pxrd_encoder.max_seq_len=2048" \
       "data.datamodule.batch_size.train=4 optim.optimizer.lr=1e-3 optim.optimizer.betas=[0.9,0.999]" \
       "optim.optimizer.eps=1e-8 optim.optimizer.weight_decay=0 data.pretrained=$1"
}
run () {  # run <expname> <log> <overrides...>
  local name=$1 log=$2; shift 2
  (cd "$X" && CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     WANDB_RUN_GROUP=xtalnet-stock $P -u -m mofsolver.cli.baselines.xtalnet.run expname="$name" $(common) "$@" > "$log" 2>&1)
}
probe () {  # probe <stage> <batch> <minutes> <probe_budget> <overrides...> -> sets EP BUDGET
  local stage=$1 bs=$2 mins=$3 pb=$4; shift 4
  echo "[stock] $(date '+%a %H:%M') probing $stage (600 steps, probe budget $pb)"
  rm -f "$L/memprof_$stage.txt"
  MOFSOLVER_BUDGET=$pb MOFSOLVER_MEMPROF=$L/memprof_$stage.txt \
    run "bench-stock-$stage-probe" "$L/probe_$stage.log" "$@" +train.pl_trainer.max_steps=600 logging.wandb.mode=disabled
  rm -rf "$H"/*/"bench-stock-$stage-probe"
  BUDGET=$($P $MOFSOLVER_HOME/scripts/python/diagnostics/fit_budget.py "$L/memprof_$stage.txt" 20.5 2>> "$L/budget_$stage.txt")
  local per; per=$($P -m mofsolver.cli.baselines.batch_budget "$BUDGET" "$bs")
  read -r EP RATE PER <<< "$($P $MOFSOLVER_HOME/scripts/python/diagnostics/probe_rate.py "$L/probe_$stage.log" "$per" "$mins" 0.10)"
  if ! [ "${EP:-0}" -gt 0 ] 2>/dev/null; then echo "[stock] probe $stage failed, see $L/probe_$stage.log"; exit 1; fi
  echo "[stock] $(date '+%a %H:%M') $stage: $(tail -1 "$L/budget_$stage.txt")"
  echo "[stock] $(date '+%a %H:%M') $stage: $RATE it/s x $PER steps/epoch -> $EP epochs in $mins min"
}
best_ckpt () {  # best val_loss checkpoint recorded by the ModelCheckpoint callback of <run dir>
  $P - "$1" <<'EOF'
import sys, torch, glob, os
d = sys.argv[1]
ck = torch.load(os.path.join(d, "last.ckpt"), map_location="cpu", weights_only=False)
for k, v in ck.get("callbacks", {}).items():
    if "ModelCheckpoint" in k and v.get("best_model_path"):
        print(v["best_model_path"]); break
else:
    print(os.path.join(d, "last.ckpt"))
EOF
}
stage () {  # stage <stage> <batch> <minutes> <probe_budget> <overrides...>
  local st=$1 bs=$2 mins=$3 pb=$4; shift 4
  probe "$st" "$bs" "$mins" "$pb" "$@"
  local warm=$(( (EP + 19) / 20 ))
  local cap; cap=$(printf '00:%02d:%02d:00' $(( (mins + 60) / 60 )) $(( (mins + 60) % 60 )))
  echo "[stock] $(date '+%a %H:%M') $st: $EP epochs, warm-up $warm, cap $cap, precision $PREC, budget $BUDGET"
  MOFSOLVER_BUDGET=$BUDGET run "bench-stock-$st" "$L/$st.log" "$@" data.train_max_epochs=$EP optim.lr_scheduler.warmup=$warm \
      "+train.pl_trainer.max_time=\"$cap\""
  local rc=$? dir; dir=$(ls -dt "$H"/*/"bench-stock-$st" 2>/dev/null | head -1)
  if [ $rc -ne 0 ] || [ ! -f "$dir/last.ckpt" ]; then echo "[stock] $st FAILED rc=$rc, see $L/$st.log"; exit 1; fi
  grep -aq "max_time\|Time limit reached" "$L/$st.log" && echo "[stock] WARNING: $st stopped by the time cap"
  best_ckpt "$dir" > "$L/$st.ckptpath"
  echo "[stock] $(date '+%a %H:%M') $st OK -> $(cat "$L/$st.ckptpath")"
}

if [ "$FROM" = cpcp ]; then stage cpcp 8 "$CPCP_MIN" 270000 $(cpcp_args); fi
stage ccsg 4 "$CCSG_MIN" 150000 $(ccsg_args "$(cat "$L/cpcp.ckptpath")")
echo "[stock] $(date '+%a %H:%M') ALL DONE"
