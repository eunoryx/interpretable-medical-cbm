#!/usr/bin/env bash
# Derm7pt: ResNet-18 classifier (tuned on val) and concept bottleneck models (joint lambda sweep, independent), 3 seeds.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
$PY tune_classifier.py sweep            # grid in config.CLF_TUNE, one seed
$PY tune_classifier.py seeds --pick 0   # chosen setting (lr 1e-4, 12 epochs, strong aug) on seeds 0, 1, 2
$PY train_classifier.py                 # Study 1 classifier used by the first SAE audit
$PY train_cbm.py                        # joint CBM lambda sweep x seeds + independent CBM x seeds, tables, features
$PY -m jobs.d7_rescore                  # val re-score of the saved checkpoints (results/derm7pt/rescore/report.md)
