#!/usr/bin/env bash
# MOFSolver candidates of the benchmark panel: D connectivities (seeds 0..D-1), 64 placements each, geometric refinement (1,500 steps), the TOP
# placements of lowest objective relaxed under restraints; D x TOP candidates per instance (about 2.5 h per connectivity on one RTX 4090).
#   06_sample.sh [D=5] [TOP=2] [LIMIT]
set -eu
. "$(dirname "$0")/../env.sh"
D=${1:-5}; TOP=${2:-2}; LIM=${3:-}; LA=${LIM:+--limit $LIM}
PAN=bench_${MOFSOLVER_DATASET}_test; CK=$WEIGHTS/topology_midi_$MOFSOLVER_DATASET.pt
[ -f $CACHE/panel_$PAN.json ] || $PY -m mofsolver.cli.data.hmof.instances    # the instances in the cells selected by the lattice stage
mkdir -p $RUNS/gen $RUNS/place $RUNS/bench
for d in $(seq 0 $((D - 1))); do
  t=${PAN}_pred_d$d
  [ -f $RUNS/gen/$t.npz ] || $PY -m mofsolver.cli.predict.structure.sample_connectivity --model joint --checkpoint $CK --panel $PAN --cell pred --seed $d $LA --out $RUNS/gen/$t.npz
  [ -f $RUNS/place/$t.npz ] || $PY -m mofsolver.cli.predict.structure.sample_placements --checkpoint $CK --panel $PAN --cell pred --seed $d $LA --connectivity $RUNS/gen/$t.npz --out $RUNS/place/$t.npz
  [ -f $RUNS/bench/$t/summary.json ] || $PY -m mofsolver.cli.predict.structure.place --panel $PAN --cell pred --connectivity $RUNS/gen/$t.npz --init $RUNS/place/$t.npz \
      --starts 64 --steps 1500 --mace-top $TOP --mace-procs 4 --workers 8 --seed $d $LA --dims 0,1,2,3 --out $RUNS/bench/$t
  log "$t done"
done
$PY -m mofsolver.cli.predict.structure.collect_candidates $MOFSOLVER_DATASET test $PAN pred --draws $D --top $TOP
