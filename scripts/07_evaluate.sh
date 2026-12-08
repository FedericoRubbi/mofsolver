#!/usr/bin/env bash
# Evaluation of the raw candidates of a method: scores, uniqueness, connectivity, stability, relaxed candidates and their scores.
#   07_evaluate.sh <hmof|fairmof> <method>     methods: reference mofsolver xtalnet xrdsol xrdsol_true xrd2mof decifer pxrdgen
# The relaxed candidates of the published methods are the end points of their stability relaxation; those of MOFSolver result from the restrained relaxation.
set -eu
. "$(dirname "$0")/env.sh"
DS=$1; ROW=$2; SH=${SHARDS:-4}; export OMP_NUM_THREADS=1
score() { $PY -m mofsolver.cli.evaluate.score $DS test $ROW $1 --workers $W; $PY -m mofsolver.cli.evaluate.unique $DS test $ROW $1 --workers $W; $PY -m mofsolver.cli.evaluate.connectivity $DS test $ROW $1 --workers $W; }
energy() { $PY -m mofsolver.cli.evaluate.energy prep $DS test $ROW $1; $PY -m mofsolver.cli.evaluate.energy run $DS test $ROW $1 --shards $SH; $PY -m mofsolver.cli.evaluate.energy merge $DS test $ROW $1; }
[ $ROW = reference ] && $PY -m mofsolver.cli.evaluate.energy refs $DS test
score raw; energy raw
[ $ROW = reference ] && exit 0
case $ROW in mofsolver*) ;; *) $PY -m mofsolver.cli.evaluate.energy relaxed $DS test $ROW ;; esac
score relaxed; energy relaxed
