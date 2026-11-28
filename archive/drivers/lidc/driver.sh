#!/usr/bin/env bash
# Unattended LIDC chain (2026-11-23). Waits on markers; every stage resumes (finished work is skipped) and is
# retried up to 3 times; after that results/lidc/STOPPED.md is written. Never reads the test split for models.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8
R=results/lidc; D=$R/data; LOG=$R/driver_log.md
mkdir -p $R/logs
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') | $*" | tee -a "$LOG"; }
stopped() { printf "# STOPPED\n\n%s\n\nTime: %s\nSee %s for the stage log.\n" "$1" "$(date)" "$LOG" > $R/STOPPED.md; note "STOPPED: $1"; exit 1; }
stage() {  # stage <name> <done-marker-file> <command...>
  local name=$1 marker=$2; shift 2
  [ -f "$marker" ] && { note "$name: already done"; return 0; }
  for a in 1 2 3 4; do
    note "$name: attempt $a"
    "$@" >> "$R/logs/$name.txt" 2>&1 && [ -f "$marker" ] && { note "$name: done"; return 0; }
    [ -f "$R/STOPPED.md" ] && exit 1
    sleep 30
  done
  stopped "stage '$name' failed 4 times (1 run + 3 resumes); last lines: $(tail -5 $R/logs/$name.txt | tr '\n' ' ')"
}
note "driver start; free C: $(df -h /c | awk 'NR==2{print $4}')"

# 1. download + cropping (resumes from stream_done.jsonl). Liveness = a python process whose command line runs
#    lidc.stream_all; if none is running and the stream has not logged ",end", resume it (up to 3 times).
stream_running() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'lidc.stream_all' }).Count" 2>/dev/null | tr -dc '0-9'; }
until grep -q ",end" $D/stream_free_space.csv 2>/dev/null; do
  sleep 60
  grep -q ",end" $D/stream_free_space.csv 2>/dev/null && break
  if [ "$(stream_running)" = "0" ]; then
    grep -q "ABORT" $D/stream_free_space.csv && stopped "free space on C: fell below 10 GB during download"
    n=$(cat $R/stream_restarts 2>/dev/null || echo 0)
    [ "$n" -ge 3 ] && stopped "download/cropping stopped 4 times; resume log: $D/stream_done.jsonl"
    echo $((n+1)) > $R/stream_restarts; note "stream not running and not finished -> resume $((n+1))"
    $PY -m lidc.stream_all >> $D/stream_stdout.txt 2>&1
  fi
done
grep -q "ABORT" $D/stream_free_space.csv && stopped "free space on C: fell below 10 GB during download"
note "download + cropping finished"

# 2. data report
stage datareport $D/gates_input.json bash -c "$PY -m lidc.datareport > $D/datareport_raw.txt 2>&1 && { echo '# LIDC data report (Step 2)'; echo; echo '\`\`\`'; cat $D/datareport_raw.txt; echo '\`\`\`'; } > $D/datareport.md"

# 3. gates
$PY -m lidc.gates >> $LOG 2>&1; rc=$?
[ $rc -ne 0 ] && { note "gate failed (see STOPPED.md)"; exit 1; }
note "all gates passed"

# 4. wait for BrEaST (GPU priority)
until [ -f results/breast/DONE ]; do
  [ -f results/breast/FAILED ] && { note "BrEaST reported FAILED - continuing LIDC (BrEaST no longer holds the GPU)"; break; }
  sleep 60
done
note "BrEaST finished (or failed) -> LIDC GPU work starts"

# 5. fix cells / reference / Bonferroni before any model
grep -q "cells_fixed=None" config.py && { $PY -m lidc.fix_cells >> $R/logs/fix_cells.txt 2>&1 || stopped "fix_cells failed"; }
note "cells fixed: $($PY -c "import config as C;f=C.LIDC['cells_fixed'];print(f['formula'], '| n_null', f['n_null'])")"

# 6. training, SAE, units, attribution
stage train $R/runs/timing_train.json $PY -m lidc.train
LAM=$($PY -c "import json;print('%g'%json.load(open('$R/runs/chosen_lambda.json'))['lam'])")
for S in 0 1 2; do
  for BK in classifier_seed$S joint_lam${LAM}_seed$S independent_seed$S; do
    stage sae_$BK $R/sae/$BK/chosen.json $PY -m lidc.sae --backbone $BK
    grep -q '"chosen": null' $R/sae/$BK/chosen.json && { note "$BK: no SAE setting met FVU <= 0.20 - its unit/attribution stages are skipped"; continue; }
    stage units_$BK $R/units/$BK/summary.csv $PY -m lidc.units --backbone $BK
  done
  stage attribution_seed$S $R/attribution/seed$S/cells.csv $PY -m lidc.attribution --seed $S
done

# 7. final report
stage final_report $R/final_report.md $PY -m lidc.final_report
note "ALL DONE"
