#!/usr/bin/env bash
# LIDC concept-head improvement study (post hoc), variants V1-V5 (V5 rerun in fp32), decision rule, report.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
$PY -m lidc.heads ceiling
for V in V1 V2 V3 V4 V5; do $PY -m lidc.heads train --variant $V; done
$PY -m lidc.heads decide
$PY -m lidc.heads report                # results/lidc/heads/report.md (V5 fp32: results/lidc/heads/v5_fp32/)
