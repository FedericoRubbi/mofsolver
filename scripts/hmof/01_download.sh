#!/usr/bin/env bash
# Public inputs of the hMOF-100 experiments.
#   hMOF-100 records and the XtalNet checkpoints   https://zenodo.org/records/13629658   (XtalNet authors)
#   uMOF-MH potential                              https://doi.org/10.6084/m9.figshare.33311829   (CC BY 4.0)
#   weights and candidates of this thesis          the release assets of this repository
# The Zenodo and figshare archives are downloaded manually; the release assets are downloaded with the GitHub CLI, if available.
set -eu
. "$(dirname "$0")/../env.sh"
mkdir -p $DATA/release
echo "1. Download and unpack the XtalNet data archive of Zenodo record 13629658 so that this folder exists:"
echo "     $DATA/release/hmof_100/{train,val,test}.lmdb"
echo "   and, for the XtalNet baseline, its checkpoints as $WEIGHTS/xtalnet/hmof_100"
echo "2. Download umof_models.zip from figshare (10.6084/m9.figshare.33311829) and put uMOF-MH.model at"
echo "     $WEIGHTS/uMOF-MH.model"
if command -v gh > /dev/null; then
  gh release download v2.0.0 -R FedericoRubbi/mofsolver -D $WEIGHTS -p '*.pt' -p 'error_model_hmof.json' -p 'SHA256SUMS' --skip-existing
  mkdir -p $DATA/lattice && [ -f $WEIGHTS/error_model_hmof.json ] && cp -n $WEIGHTS/error_model_hmof.json $DATA/lattice/error_model.json || true
  mkdir -p $MOFSOLVER_DATA/candidates && gh release download v2.0.0 -R FedericoRubbi/mofsolver -D $MOFSOLVER_DATA/candidates -p hmof_test_candidates.tar --skip-existing
  tar -C $MOFSOLVER_DATA/candidates -xf $MOFSOLVER_DATA/candidates/hmof_test_candidates.tar
else
  echo "3. Download the assets of the release v2.0.0 of this repository: *.pt -> $WEIGHTS/, error_model_hmof.json -> $DATA/lattice/error_model.json, hmof_test_candidates.tar -> unpack in $MOFSOLVER_DATA/candidates/"
fi
for f in $DATA/release/hmof_100/train.lmdb $WEIGHTS/uMOF-MH.model; do [ -e $f ] && log "found $f" || log "MISSING $f"; done
