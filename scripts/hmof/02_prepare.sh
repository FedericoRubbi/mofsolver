#!/usr/bin/env bash
# Preparation of hMOF-100 (about 1 h on 12 cores). Outputs are written to $CACHE unless stated otherwise; completed steps are skipped.
#  1. Records          cli.data.hmof.convert: one LMDB file per split ($DATA/records/{split}.lmdb), one entry per structure with the atomic
#                      numbers, fractional coordinates, cell and simulated pattern.
#  2. Coarse rows      cli.features.build_coarse: bonds by the distance rule; metal bonds are cut; each organic component becomes one linker
#                      block and every other non-metal atom remains an explicit node; structures with an infinite organic component are
#                      excluded. {split}.npy holds one row per structure (nodes, adjacency, channels (metal, block, donor rank), map from
#                      atoms to nodes, cell); registry_{split}.json holds one entry per linker type (canonical graph, SMILES, candidate
#                      donors, number of ranks K, symmetries).
#  3. Conformers       cli.features.build_conformers: up to 8 RDKit conformers per linker type, heavy atoms in canonical order (conformers.npz).
#                      On the first run, cli.features.fix_smiles rebuilds from the bond graph the SMILES of the types whose embedding failed,
#                      and the second build_conformers run embeds those types.
#  4. Reference audit  scripts/python/diagnostics/audit_references.py: decomposition of each deposited structure into its coarse row and the cell translation
#                      of every bond; dimension, interpenetration and wildcard contacts per structure (audit/audit_{split}.json and
#                      audit/audit_{split}_per_structure.json).
#  5. Targets          cli.data.hmof.select_targets: check that the 200 benchmark targets of panels/hmof_test.json are reproduced.
#  6. Panels           cli.data.hmof.panels: the targets that Topology MiDi can express (panel_test.json, 198 of 200) and two validation
#                      panels of 100 structures (panel_dev.json, panel_tuning.json).
#  7. Points           cli.features.build_points: the coarse row with one point per node and one per candidate donor (joint_{split}.npy);
#                      these are the targets of Topology MiDi.
set -eu
. "$(dirname "$0")/../env.sh"
REG=$CACHE/registry_train.json,$CACHE/registry_val.json,$CACHE/registry_test.json
[ -f $DATA/records/test.lmdb ] || $PY -m mofsolver.cli.data.hmof.convert --src $DATA/release/hmof_100 --out $DATA/records
[ -f $CACHE/train.audit.json ] || $PY -m mofsolver.cli.features.build_coarse --splits val,test,train --outdir $CACHE --workers $W
log "coarse rows and linker registries"
if [ ! -f $CACHE/fix_smiles.audit.json ]; then
  $PY -m mofsolver.cli.features.build_conformers --registries $REG --out $CACHE/conformers.npz --workers $W
  $PY -m mofsolver.cli.features.fix_smiles
fi
$PY -m mofsolver.cli.features.build_conformers --registries $REG --out $CACHE/conformers.npz --workers $W
log "conformers"
mkdir -p $CACHE/audit
for s in test val train; do [ -f $CACHE/audit/audit_$s.json ] || $PY $MOFSOLVER_HOME/scripts/python/diagnostics/audit_references.py --split $s --workers $W --out $CACHE/audit/audit_$s.json > /dev/null; done
$PY -m mofsolver.cli.data.hmof.select_targets
$PY -m mofsolver.cli.data.hmof.panels
for s in test val train; do [ -f $CACHE/joint_$s.npy ] || $PY -m mofsolver.cli.features.build_points --split $s --workers $W; done
log "points; done"
