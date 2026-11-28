#!/usr/bin/env bash
# LIDC segmentation head: reader-outline masks, shape probes, joint CBM + auxiliary segmentation head (B2), report.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
$PY -m lidc.shape_masks
$PY -m lidc.shape_probe                 # results/lidc/shape/REPORT.md
$PY -m lidc.shape_seg --variant b2
$PY -m jobs.seg_report                  # results/lidc/seghead/report.md
