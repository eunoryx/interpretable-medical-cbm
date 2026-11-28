#!/usr/bin/env bash
# One BrEaST fold, all stages. Every step skips finished work, so rerunning resumes after a memory-guard stop.
#   bash breast/fold_pipeline.sh <repeat> <fold> [clf_only]
set -o pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8
R=$1; F=$2; T="r${R}f${F}"
# Clean pause: checked only at the START of a fold, so a fold in progress always finishes.
if [ -f results/breast/PAUSE ]; then echo "STOPPED (paused by results/breast/PAUSE) before $T"; exit 1; fi
D=results/breast/runs/$T; mkdir -p "$D"
if [ "$3" = "clf_only" ]; then
  $PY -m breast.train --repeat $R --fold $F 2>&1 | tee -a "$D/stdout.txt" | grep -vE "ep +[0-9]+ \||Warning|warnings.warn" || { echo "STOPPED $T train"; exit 1; }
  exit 0
fi
$PY -m breast.train --repeat $R --fold $F --features 2>&1 | tee -a "$D/stdout.txt" | grep -vE "ep +[0-9]+ \||Warning|warnings.warn" || { echo "STOPPED $T train"; exit 1; }
LAM=$($PY -c "import json;print('%g'%json.load(open('$D/chosen_lambda.json'))['lam'])")
for BK in classifier joint_lam$LAM independent; do
  $PY -m breast.sae --repeat $R --fold $F --backbone $BK 2>&1 | tee -a "$D/stdout_sae.txt" || { echo "STOPPED $T sae $BK"; exit 1; }
  $PY -m breast.units --repeat $R --fold $F --backbone $BK 2>&1 | tee -a "$D/stdout_units.txt" || { echo "STOPPED $T units $BK"; exit 1; }
done
$PY -m breast.attribution --repeat $R --fold $F 2>&1 | tee -a "$D/stdout_attribution.txt" || { echo "STOPPED $T attribution"; exit 1; }
echo "DONE $T"
