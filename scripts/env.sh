# Locations and interpreters, sourced by every script; each can be overridden in the environment.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export MOFSOLVER_HOME=${MOFSOLVER_HOME:-$HERE} MOFSOLVER_DATA=${MOFSOLVER_DATA:-$HERE/data} MOFSOLVER_DATASET=${MOFSOLVER_DATASET:-hmof}
PY=${PY:-python}                                            # environment `mofsolver` (environments/mofsolver.yml)
export MOFSOLVER_MACE_PYTHON=${MOFSOLVER_MACE_PYTHON:-python}   # environment `mofsolver-mace` (environments/mace.yml)
export WANDB_MODE=${WANDB_MODE:-disabled}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=$MOFSOLVER_DATA/$MOFSOLVER_DATASET; CACHE=$DATA/cache; RUNS=$DATA/runs; WEIGHTS=${MOFSOLVER_WEIGHTS:-$MOFSOLVER_DATA/weights}
W=${W:-12}                                                  # CPU workers
mkdir -p $CACHE $RUNS $WEIGHTS $DATA/logs
log() { echo "[$(date '+%F %H:%M')] $*"; }
