#!/bin/bash
# Xrd2MOF with the released weights (zero-shot) on a benchmark panel, selected by the panel label.
#   create_data on all supported targets -> CLIP embedding (mofsolver.cli.baselines.xrd2mof.embed, CPU)
#   single route (one-linker targets): building-block match, single site counts, CG diffusion, reorganisation, assembly
#   dual route (two-linker targets): match with proportions, dual site counts, CG diffusion, split -> Ewald -> merge, assembly
# K: --num_evals 3 draws x 4 site-count hypotheses = 12 candidates per target; the benchmark retains the first 10 in draw-major order.
# The generation model reads its input from the fixed path data/feature_extract_data/dataset_emb_processed_diff.pt (model hyperparameters).
# Each route copies its file to this path; the original file is saved once and restored at the end.
#   xrd2mof.sh bench_fairmof_test | bench_hmof_test
set -e
HERE=$(cd "$(dirname "$0")/../.." && pwd)
export MOFSOLVER_HOME=${MOFSOLVER_HOME:-$HERE} MOFSOLVER_DATA=${MOFSOLVER_DATA:-$HERE/data}
B=$MOFSOLVER_HOME; D0=$MOFSOLVER_DATA/baselines; P=${PY:-python}; mkdir -p $D0/logs
cd $MOFSOLVER_HOME/third_party/xrd2mof
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES="" X2M_LABEL=$1
L=$1; PY=$P; M=src; D=$M/data/$L; F=$M/data/feature_extract_$L
O=$M/data/generation_data_$L; FIX=$M/data/feature_extract_data/dataset_emb_processed_diff.pt
G=$PWD/$M/generation_model; NE=${NE:-3}
log() { echo "[xrd2mof $L] $(date '+%a %H:%M') $*"; }
[ -f $FIX.v3dev ] || cp $FIX $FIX.v3dev
mkdir -p $F $O
if [ ! -f $D/dataset.pt ]; then
  nice -n 10 $PY -u $M/create_data/metal_nodes.py --input_csv $D/test_cases_all.csv --output_csv $D
  nice -n 10 $PY -u $M/create_data/organic_linkers.py --input_csv $D/test_cases_all.csv --output_dir $D
  nice -n 10 $PY -u $M/create_data/create_dataset.py --input_csv $D/test_cases_all.csv --output_pt $D/dataset.pt --error_log_file $D/log.txt
fi
log "dataset ready"
[ -f $F/dataset_emb.pt ] || nice -n 10 $PY -u -m mofsolver.cli.baselines.xrd2mof.embed
log "embedding ready"
route() {  # route single|dual
  local r=$1 csv=$D/test_cases.csv sfx= cnt=single
  [ $r = dual ] && { csv=$D/test_cases_dual.csv; sfx=_dual; cnt=dual; }
  [ $(wc -l < $csv) -gt 1 ] || { log "$r: no targets"; return 0; }
  [ -f $F/dataset_emb_processed$sfx.pt ] || nice -n 10 $PY -u $M/pretrained_model/script/process_feature_embedding.py \
      --pt_file $F/dataset_emb.pt --smi_csv $csv --bbs_space $M/data/database/valid_bbs_space_408626.pt \
      --map_linker_table $M/data/database/linker_valence_table.pt --output $F/dataset_emb_processed$sfx.pt
  [ -f $F/dataset_emb_processed_diff$sfx.pt ] || nice -n 10 $PY -u $M/pretrained_model/script/cal_num_type_to_diffusion_$cnt.py \
      --input_pt $F/dataset_emb_processed$sfx.pt --output_pt $F/dataset_emb_processed_diff$sfx.pt
  local gen=$O/gen_csp_${L}${sfx}_num_eval_$NE.pt
  if [ ! -f $gen ]; then
    cp $F/dataset_emb_processed_diff$sfx.pt $FIX
    (cd $G/scripts && PROJECT_ROOT=$G PYTHONPATH=$G nice -n 10 $PY -u evaluate.py --model_path $G/output/hydra/singlerun/2025-04-03/CSP_CGmof50 \
        --num_evals $NE --label ${L}${sfx} --out_path $PWD/$O)
  fi
  log "$r: generation done"
  export PYTHONPATH=$PWD/$M/assemble
  if [ $r = single ]; then
    mkdir -p $O/single
    [ -f $O/single/processed.pt ] || nice -n 10 $PY -u $M/assemble/Single-MOF_reorganize.py --input_pt $gen --bbs_pt $F/dataset_emb_processed_diff.pt --output_pt $O/single/processed.pt
    [ -d $O/single/cif ] || nice -n 10 $PY -u $M/assemble/mofdiff/scripts/assemble.py --input $O/single/processed.pt > $O/assemble_single.log 2>&1
  else
    mkdir -p $O/dual
    [ -d $O/dual/split ] || nice -n 10 $PY -u $M/assemble/Dual-MOF/Dual_data_split.py --input_pt $gen --bbs_pt $F/dataset_emb_processed_diff_dual.pt --output_dir $O/dual/split
    if [ ! -f $O/dual/processed.pt ]; then
      for p in $O/dual/split/part_*; do nice -n 10 $PY -u $M/assemble/Dual-MOF/Dual_ewald_summation.py --input_dir $p --output_dir $O/dual/split_pro --workers ${W:-10}; done
      nice -n 10 $PY -u $M/assemble/Dual-MOF/Dual_data_merge.py --input_folder $O/dual/split_pro --output_file $O/dual/processed.pt
    fi
    [ -d $O/dual/cif ] || nice -n 10 $PY -u $M/assemble/mofdiff/scripts/assemble.py --input $O/dual/processed.pt > $O/assemble_dual.log 2>&1
  fi
  log "$r: $(ls $O/$r/cif 2>/dev/null | wc -l) CIFs"
}
route single
route dual
cp $FIX.v3dev $FIX
log "DONE"
