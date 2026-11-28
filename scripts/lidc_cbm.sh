#!/usr/bin/env bash
# LIDC: classifier, joint CBM (lambda grid), independent CBM, 3 seeds; SAE audit per backbone; attribution; report.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
$PY -m lidc.train
LAM=$($PY -c "import json;print('%g'%json.load(open('results/lidc/runs/chosen_lambda.json'))['lam'])")
for S in 0 1 2; do
  for BK in classifier_seed$S joint_lam${LAM}_seed$S independent_seed$S; do
    $PY -m lidc.sae --backbone $BK
    $PY -m lidc.units --backbone $BK
  done
  $PY -m lidc.attribution --seed $S
done
$PY -m lidc.final_report                # results/lidc/final_report.md
