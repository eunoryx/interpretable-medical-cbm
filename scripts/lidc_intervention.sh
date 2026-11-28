#!/usr/bin/env bash
# LIDC concept-intervention test (post hoc). Val only.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
$PY -m lidc.intervention                # results/lidc/intervention/report.md
