#!/usr/bin/env bash
# Short refinement of the relaxed candidates against the pattern (thesis, Section 'Refinement against the Pattern') and its scores.
#   08_refine_against_pattern.sh <hmof|fairmof> <method> [weight=1]     stage `refined_strong` (weight 1) or `refined` (weight 0.03)
set -eu
. "$(dirname "$0")/env.sh"
DS=$1; ROW=$2; LAM=${3:-1}; SH=${SHARDS:-4}; TAG=refined_strong; [ $LAM = 0.03 ] && TAG=refined
export OMP_NUM_THREADS=1
$PY -m mofsolver.cli.predict.structure.refine_against_pattern prep $DS test $ROW --tag $TAG
$PY -m mofsolver.cli.predict.structure.refine_against_pattern run $DS test $ROW --lam $LAM --steps 100 --tag $TAG --shards $SH
$PY -m mofsolver.cli.predict.structure.refine_against_pattern merge $DS test $ROW --tag $TAG
$PY -m mofsolver.cli.evaluate.score $DS test $ROW $TAG --workers $W; $PY -m mofsolver.cli.evaluate.unique $DS test $ROW $TAG --workers $W; $PY -m mofsolver.cli.evaluate.connectivity $DS test $ROW $TAG --workers $W
$PY -m mofsolver.cli.evaluate.energy prep $DS test $ROW $TAG; $PY -m mofsolver.cli.evaluate.energy run $DS test $ROW $TAG --shards $SH; $PY -m mofsolver.cli.evaluate.energy merge $DS test $ROW $TAG
