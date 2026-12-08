#!/usr/bin/env bash
# PXRDGen (Code Ocean capsule 7727770), trained on one dataset and sampled on its test panel on the local GPU.
# Main recipe of the authors (code/xrd2struc/train.sh 1.1, code/CL/train.sh first CNN line):
#   CL   contrastive XRD-structure pretraining, CNN XRD encoder, temperature 0.05, Adam 1e-3, weight decay 0, cosine decay to 1e-7
#   flow xrd2struc CSPFlow (model=flow), XRD encoder initialised from last_one.ckpt of CL and trained (encoder_xrd_fix=false)
# Sampling: evaluate_flow.py (infer_timesteps 200) with --num_evals 10 on the 200 test targets -> row pxrdgen.
# Rietveld refinement (the RR module) is not applied. For each stage, a 300-step probe determines the edge budget for a peak of 20.5 GiB and
# the step rate. The number of epochs is the largest that fits the time budget of the stage (10 % reserved for validation
# and checkpoints), so that the released schedules (CL: cosine over max_epochs; flow: ReduceLROnPlateau) are applied unmodified.
#   pxrdgen.sh fairmof|hmof        time budgets in minutes: CL_MIN (default 150), FLOW_MIN (default 720)
set -u
HERE=$(cd "$(dirname "$0")/../.." && pwd)
export MOFSOLVER_HOME=${MOFSOLVER_HOME:-$HERE} MOFSOLVER_DATA=${MOFSOLVER_DATA:-$HERE/data}
B=$MOFSOLVER_HOME; D0=$MOFSOLVER_DATA/baselines; P=${PY:-python}; mkdir -p $D0/logs
DS=$1
D=$D0/pxrdgen/$DS; R=$D0/runs/pxrdgen/$DS; L=$D0/logs/pxrdgen_$DS; mkdir -p $R $L
CL_MIN=${CL_MIN:-150}; FLOW_MIN=${FLOW_MIN:-720}
log() { echo "[pxrdgen $DS] $(date '+%a %H:%M') $*"; }
COMMON="data.file_path=$D logging.wandb.mode=disabled logging.wandb.project=mofsolver logging.wandb_watch.log=null"
CL_ARGS="expname=CL_CNN_0_05 model.temperature=0.05 model.encoder_xrd._target_=app.model.encoder_xrd.xrd_encoder_CNN optim.optimizer.weight_decay=0 optim.optimizer.lr=1e-3 optim.lr_scheduler.eta_min=1e-7"
FLOW_ARGS="expname=flow_CNN_0.05 model=flow model.encoder_xrd_fix=false model.encoder_xrd._target_=pxrdgen.model.encoder_xrd.xrd_encoder_CNN model.encoder_xrd_ckpt=CL_CNN_0_05.ckpt"

run() {  # run <stage CL|xrd2struc> <log> <overrides...>
  local st=$1 lg=$2; shift 2
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_RUN_GROUP=pxrdgen-$DS \
    $P -u -m mofsolver.cli.baselines.pxrdgen.run $st $COMMON "$@" > $lg 2>&1
}
probe() {  # probe <stage> <minutes> <overrides...>  -> BUDGET EP
  local st=$1 mins=$2; shift 2
  rm -f $L/memprof_$st.txt
  MOFSOLVER_BUDGET=100000 MOFSOLVER_MEMPROF=$L/memprof_$st.txt run $st $L/probe_$st.log workpath=$R/probe_$st \
    +logging.pl_trainer.max_steps=300 logging.wandb.mode=disabled "$@"
  rm -rf $R/probe_$st
  BUDGET=$($P $MOFSOLVER_HOME/scripts/python/diagnostics/fit_budget.py $L/memprof_$st.txt 20.5 2>> $L/budget_$st.txt) || { log "probe $st FAILED"; exit 1; }
  EP=$($P - $L/memprof_$st.txt $D/train.pt $BUDGET $mins <<'EOF'
import sys, numpy as np, torch
from mofsolver.models.training.budget import BudgetBatchSampler
m = np.loadtxt(sys.argv[1], ndmin=2)[30:]
rate = (len(m) - 1) / (m[-1, 3] - m[0, 3])                      # steps / s at the probe budget
per_n2 = rate * m[:, 1].mean()                                   # sum N^2 / s (cost ~ edges)
natoms = [int(d["graph_arrays"][4]) for d in torch.load(sys.argv[2], weights_only=False)]
s = BudgetBatchSampler(natoms, 256, int(sys.argv[3]))
epoch_n2 = sum(n * n for n in natoms)
sec = max(epoch_n2 / per_n2, len(s) / rate)                      # edge-bound, or step-bound for small structures
ep = int(float(sys.argv[4]) * 60 * 0.9 // sec)
print(max(ep, 1))
print(f"rate {rate:.2f} steps/s at mean sumN2 {m[:, 1].mean():.0f}; {len(s)} batches/epoch; ~{sec / 60:.1f} min/epoch -> {max(ep, 1)} epochs", file=sys.stderr)
EOF
  2>> $L/budget_$st.txt)
  log "$st: $(tail -2 $L/budget_$st.txt | tr '\n' ' ')"
}

# CL
if [ ! -f $R/xrd2struc/pre_ckpt/CL_CNN_0_05.ckpt ]; then
  probe CL $CL_MIN $CL_ARGS
  # main.py ends with trainer.test(ckpt_path='last'), which newer Lightning may refuse: training is judged by its checkpoint
  MOFSOLVER_BUDGET=$BUDGET run CL $L/CL.log workpath=$R/CL optim.max_epochs=$EP $CL_ARGS
  CK=$(ls -t $R/CL/outputs/*/CL_CNN_0_05/last_one.ckpt 2>/dev/null | head -1)
  [ -n "$CK" ] && grep -aq "max_epochs=$EP. reached\|Start testing" $L/CL.log || { log "CL FAILED (see $L/CL.log)"; exit 1; }
  mkdir -p $R/xrd2struc/pre_ckpt
  $P - $CK $R/xrd2struc/pre_ckpt/CL_CNN_0_05.ckpt <<'EOF' || { log "encoder extraction FAILED"; exit 1; }
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["state_dict"]
enc = {k[len("encoder_xrd."):]: v for k, v in sd.items() if k.startswith("encoder_xrd.")}
assert enc, "no encoder_xrd.* weights"
torch.save(enc, sys.argv[2]); print("encoder", len(enc), "tensors <-", sys.argv[1])
EOF
  log "CL done ($EP epochs) -> $CK"
fi

# flow
RUN=$(ls -dt $R/xrd2struc/outputs/*/flow_CNN_0.05 2>/dev/null | head -1)
if [ -z "$RUN" ] || [ ! -f "$RUN/last_one.ckpt" ]; then
  probe xrd2struc $FLOW_MIN $FLOW_ARGS model.ckpt_path=$R/xrd2struc/pre_ckpt/
  echo $BUDGET > $L/flow_budget.txt
  MOFSOLVER_BUDGET=$BUDGET run xrd2struc $L/flow.log workpath=$R/xrd2struc optim.max_epochs=$EP $FLOW_ARGS
  RUN=$(ls -dt $R/xrd2struc/outputs/*/flow_CNN_0.05 2>/dev/null | head -1)
  [ -n "$RUN" ] && [ -f $RUN/last_one.ckpt ] && grep -aq "max_epochs=$EP. reached\|Start testing" $L/flow.log || { log "flow FAILED (see $L/flow.log)"; exit 1; }
  log "flow done ($EP epochs) -> $RUN"
fi

# sampling: the authors' evaluate_flow.py, last_one.ckpt (label -1), 10 samples per target
OUT=$RUN/last_sample10_0.pt
if [ ! -f $OUT ]; then
  MOFSOLVER_BUDGET=$(cat $L/flow_budget.txt) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $P -u -m mofsolver.cli.baselines.pxrdgen.run eval --model_path $RUN --num_evals 10 --label -1 > $L/sample.log 2>&1 || { log "sampling FAILED"; exit 1; }
fi
log "sampling done -> $OUT"
$P -m mofsolver.cli.baselines.pxrdgen.candidates $DS $OUT
