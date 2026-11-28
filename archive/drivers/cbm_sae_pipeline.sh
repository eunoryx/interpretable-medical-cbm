#!/usr/bin/env bash
# Study 2: SAE step for CBM backbones (features -> SAE sweep -> unit analysis -> within-diagnosis).
# Restartable: the sweep resumes finished settings; an analysis step is skipped if its outputs are
# complete, and an incomplete output folder from an interrupted run is removed and redone.
#     bash cbm_sae_pipeline.sh joint_lam0.1_seed1 independent_seed1 ...
#     (a run under checkpoints/cbm/improve/<variant>/ is passed as improve/<variant>/<run>; its
#      unit-analysis folder is results/units/cbm_improve_<variant>_<run>)
# Train/val only; test is never read.
set -u -o pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
HAM="$HAM10000_DIR"
for R in "$@"; do
  N=cbm_${R////_}; D=results/sae/cbm/$R; U=results/units/$N
  mkdir -p "$D"
  echo "=== $R: SAE sweep"
  $PY train_sae.py --extra-dir "$HAM" --backbone "cbm/$R" --resume 2>&1 | tee -a "$D/stdout_sweep.txt" || { echo "STOPPED $R sweep"; exit 1; }
  test -f "checkpoints/sae/cbm/$R/sae_best.pt" || { echo "STOPPED $R: no SAE chosen"; exit 1; }
  if [ ! -f "$U/run_info.json" ]; then
    [ -d "$U" ] && { echo "removing incomplete $U"; rm -rf "$U"; }
    echo "=== $R: unit analysis"
    $PY analyze_units.py --sae "checkpoints/sae/cbm/$R/sae_best.pt" --run-name "$N" \
        --label "CBM $R, train+aug30+HAM10000" 2>&1 | tee "$D/stdout_units.txt" || { echo "STOPPED $R units"; exit 1; }
    cp "$D/stdout_units.txt" "$U/stdout.txt"
  fi
  if [ ! -f "$U/within_dx/run_info.json" ]; then
    [ -d "$U/within_dx" ] && rm -rf "$U/within_dx"
    echo "=== $R: within-diagnosis"
    $PY within_dx.py --run-name "$N" 2>&1 | tee "$U/stdout_within_dx.txt" || { echo "STOPPED $R within_dx"; exit 1; }
    cp "$U/stdout_within_dx.txt" "$U/within_dx/stdout.txt"
  fi
  echo "=== $R: DONE"
done
echo PIPELINE_OK
