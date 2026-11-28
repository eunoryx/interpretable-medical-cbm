#!/usr/bin/env bash
# Follow-up analyses: leakage vs input mismatch, why the pooled SAE audit has low power, SAE on layer4 spatial positions.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
$PY -m jobs.hard_dx                     # results/lidc/hard_dx/report.md
$PY -m jobs.power                       # results/lidc/power/report.md
$PY -m jobs.spatial_sae                 # results/lidc/spatial_sae/report.md
