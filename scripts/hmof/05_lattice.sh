#!/usr/bin/env bash
# Lattice stage on hMOF-100.
#   05_lattice.sh prep     features of the records (reflections, linkers), index caches, true primitive lattices
#   05_lattice.sh train    Reflection Transformer (600 epochs), then Lattice DDPM and Indexing MDLM (120,000 steps each). In the thesis,
#                          weights pretrained on hFair-MOF (private) are fine-tuned; they are specified by INIT_RT, INIT_DDPM, INIT_MDLM. Otherwise the models
#                          are trained from scratch on hMOF-100 and the results differ from those of the thesis
#   05_lattice.sh pool     the 447 candidate cells per pattern, refined and scored: validation (chooses the edit time t0), then the 200 targets
#   05_lattice.sh cells    selection by figure of merit -> panels/hmof_test_cells.json (included: the cells used in the thesis)
set -eu
. "$(dirname "$0")/../env.sh"
L=$DATA/lattice; mkdir -p $L/lists $L/runs/eval; FE=mofsolver.cli.features; TR=mofsolver.cli.train; PL=mofsolver.cli.predict.lattice
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POOL_TIMEOUT=${POOL_TIMEOUT:-43200}
prep() {
  for s in train val test; do $PY -m $FE.featurise records --set hmof --split $s --workers $W; done
  $PY -m $FE.featurise table --workers $W --sets hmof; $PY -m $FE.featurise assemble
  $PY -m mofsolver.cli.data.hmof.lattice_subsets        # validation: 2,000 patterns; test: the 200 targets
  for s in train val test; do OMP_NUM_THREADS=1 $PY -m $FE.build_index --set hmof --split $s --workers $W; done
  $PY -m mofsolver.cli.features.reference_cells val test
}
train() {
  $PY -m $TR.reflection_transformer --size large --dropout 0.1 --cond-drop 0.25 --bs 48 --eval-n 512 --epochs 600 --eval-every 20 --tag hmof ${INIT_RT:+--init $INIT_RT} --resume
  cp $L/runs/bragg__large__do0.1__cd0.25__hmof/best.pt $WEIGHTS/reflection_transformer_hmof.pt
  [ -f $L/lists/rt__val.npz ] || $PY -m $PL.write_lists --ckpt $WEIGHTS/reflection_transformer_hmof.pt --split val --k 16 --seed 0 --bs 128 --out $L/lists/rt__val.npz
  $PY -m $TR.error_model --lists $L/lists/rt__val.npz --out $L/error_model.json
  $PY -m $TR.lattice_diffusion --arm L --stage ft --name ddpm --steps 120000 ${INIT_DDPM:+--init $INIT_DDPM} --errmodel $L/error_model.json; cp $L/runs/ddpm/best.pt $WEIGHTS/lattice_ddpm_hmof.pt
  $PY -m $TR.lattice_diffusion --arm D --stage ft --name mdlm --steps 120000 ${INIT_MDLM:+--init $INIT_MDLM} --errmodel $L/error_model.json; cp $L/runs/mdlm/best.pt $WEIGHTS/indexing_mdlm_hmof.pt
}
pool() {
  export OMP_NUM_THREADS=1
  local RTW=$WEIGHTS/reflection_transformer_hmof.pt LW=$WEIGHTS/lattice_ddpm_hmof.pt DW=$WEIGHTS/indexing_mdlm_hmof.pt S t
  for S in ${SPLITS:-val test}; do
    local A=$L/lists/rt__$S.npz B=$L/lists/rt48__$S.npz
    [ -f $A ] || $PY -m $PL.write_lists --ckpt $RTW --split $S --k 16 --seed 0 --bs 128 --out $A
    [ -f $B ] || $PY -m $PL.write_lists --ckpt $RTW --split $S --k 48 --seed 1 --bs 128 --out $B
    if [ ! -f $L/runs/eval/t0.json ]; then          # edit time of the Lattice DDPM: chosen on 1,024 validation patterns
      for t in 0.1 0.15 0.2 0.3 0.4 0.5 0.6 0.7 0.8 1.0; do $PY -m $PL.edit --mode sdedit --ckpt $LW --t0 $t --m 8 --lists $A --split val --n 1024 --name t0_$t --workers $W; done
      $PY - $L/runs/eval <<'EOF'
import json, sys
E, ts = sys.argv[1], [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
f = lambda t: next(v for k, v in json.load(open(f"{E}/t0_{t}.json"))["ref"].items() if k.startswith("fom@"))["inv_hkl_rec"]
json.dump({"t0": max(ts, key=f), "scores": {t: f(t) for t in ts}}, open(f"{E}/t0.json", "w"))
EOF
    fi
    t=$($PY -c "import json; print(json.load(open('$L/runs/eval/t0.json'))['t0'])")
    run() { local n=$1; shift; [ -f $L/runs/eval/${n}__$S.json ] || $PY -m "$@" --split $S --name ${n}__$S --workers $W; log "$n $S"; }
    run lists             $PL.pool_rows --baseline --lists $A
    run lists_edited      $PL.edit --mode sdedit --ckpt $LW --t0 $t --m 8 --lists $A
    run lists_relabelled  $PL.relabel --ckpt $DW --lists $A
    run ddpm_alone        $PL.pool_rows --ckpt $LW --input greedy --lists $A --k 16
    run mdlm_alone        $PL.pool_rows --ckpt $DW --input greedy --lists $A --k 16
    run more_lists        $PL.pool_rows --baseline --lists $B
    run more_lists_edited $PL.edit --mode sdedit --ckpt $LW --t0 $t --m 4 --lists $B --k-lists 48
    $PY -m mofsolver.cli.report.lattice_sources --split $S
  done
}
cells() { $PY -m mofsolver.cli.predict.lattice.select_cells --panel $MOFSOLVER_HOME/panels/hmof_test.json --split test --symprec 0.05 --out ${OUT:-$DATA/hmof_test_cells.json}; }
case ${1:?prep|train|pool|cells} in prep) prep ;; train) train ;; pool) pool ;; cells) cells ;; esac
