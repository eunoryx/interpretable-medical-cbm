#!/usr/bin/env bash
# LIDC planted-signal study. Phase 1: planted pattern at 6 strengths x 3 seeds. Phase 2 (shortcut arm): 3 strengths x 3 seeds.
# Each CBM is followed by its SAE audits (trained and random-decoder SAEs, 512 and 4096 units, 3 SAE seeds).
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
for A in 0 0.02 0.04 0.08 0.16 0.32; do for S in 0 1 2; do
  $PY -m lidc.plant cbm --phase 1 --level $A --seed $S
  $PY -m lidc.plant audit --phase 1 --level $A --seed $S
done; done
$PY -m lidc.plant report --phase 1      # results/lidc/plant/report.md
export PLANT_REPORT_DIR=results/lidc/plant/phase2_complete
for A in 0.04 0.08 0.16; do for S in 0 1 2; do
  $PY -m lidc.plant cbm --phase 2 --level $A --seed $S   # if a run gives NaN: rerun it with PLANT_FP32=1
  $PY -m lidc.plant audit --phase 2 --level $A --seed $S
done; done
$PY -m lidc.plant report --phase 2      # results/lidc/plant/phase2_complete/report.md
