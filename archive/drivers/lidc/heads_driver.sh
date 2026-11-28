#!/usr/bin/env bash
# LIDC heads study chain (config.LIDC_HEADS). Each stage resumes (finished runs/epochs skipped), up to 3 resumes.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
R=results/lidc/heads; mkdir -p $R/logs; LOG=$R/driver_log.md
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') | $*" | tee -a "$LOG"; }
stage() { local name=$1; shift
  for a in 1 2 3 4; do note "$name: attempt $a"
    "$@" >> "$R/logs/$name.txt" 2>&1 && { note "$name: done"; return 0; }
    sleep 30; done
  note "$name: FAILED 4 times"; echo "- $(date '+%F %H:%M'): stage $name failed 4 times (1 run + 3 resumes); last lines: $(tail -3 $R/logs/$name.txt | tr '\n' ' ')" >> $R/DEVIATIONS.md; return 1; }
note "start"
[ -f $R/reader_ceiling.csv ] || stage ceiling $PY -m lidc.heads ceiling
for V in V1 V2 V3 V4 V5; do stage train_$V $PY -m lidc.heads train --variant $V; done
stage decide $PY -m lidc.heads decide
if $PY -c "import json,sys;sys.exit(0 if json.load(open('$R/decision.json'))['combo'] else 1)"; then
  stage train_COMBO $PY -m lidc.heads train --variant COMBO
fi
stage report $PY -m lidc.heads report
note "ALL DONE"
