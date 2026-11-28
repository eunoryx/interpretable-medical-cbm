#!/usr/bin/env bash
# BrEaST: data preparation, 3 repeats x 5 folds of classifier / joint CBM / independent CBM, SAE audit on repeat 0,
# shape probe, cross-fold summary. Every step skips finished work.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
$PY -m breast.extract breast
$PY -m breast.extract busbra
$PY -m breast.meta
$PY -m breast.markers detect
$PY -m breast.markers associate
$PY -m breast.busbra_overlays
$PY -m breast.dupcheck
for R in 0 1 2; do for F in 0 1 2 3 4; do $PY -m breast.train --repeat $R --fold $F; done; done
for F in 0 1 2 3 4; do
  $PY -m breast.train --repeat 0 --fold $F --features
  LAM=$($PY -c "import json;print('%g'%json.load(open('results/breast/runs/r0f$F/chosen_lambda.json'))['lam'])")
  for BK in classifier joint_lam$LAM independent; do
    $PY -m breast.sae --repeat 0 --fold $F --backbone $BK
    $PY -m breast.units --repeat 0 --fold $F --backbone $BK
  done
  $PY -m breast.attribution --repeat 0 --fold $F
done
$PY -m breast.shape_probe               # results/breast/shape/REPORT.md
$PY -m breast.summary                   # results/breast/summary.md
