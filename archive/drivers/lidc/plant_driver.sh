#!/usr/bin/env bash
# LIDC plant study chain (config.LIDC_PLANT). Resumable: finished CBMs/SAEs/audits are skipped. Each stage gets
# 1 run + up to 3 resumes; a stage that still fails is logged in DEVIATIONS.md and the chain continues.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
R=results/lidc/plant; mkdir -p $R/logs; LOG=$R/driver_log.md
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') | $*" | tee -a "$LOG"; }
stage() { local name=$1; shift
  for a in 1 2 3 4; do
    "$@" >> "$R/logs/$name.txt" 2>&1 && { note "$name: done (attempt $a)"; return 0; }
    note "$name: attempt $a failed"; sleep 20; done
  echo "- $(date '+%F %H:%M'): stage $name failed 4 times (1 run + 3 resumes); skipped. Last lines: $(grep -v Warn $R/logs/$name.txt | tail -3 | tr '\n' ' ')" >> $R/DEVIATIONS.md
  return 1; }
note "driver start"
for A in 0 0.02 0.04 0.08 0.16 0.32; do for S in 0 1 2; do
  stage cbm_p1_a${A}_s$S $PY -m lidc.plant cbm --phase 1 --level $A --seed $S && \
  stage audit_p1_a${A}_s$S $PY -m lidc.plant audit --phase 1 --level $A --seed $S
done; done
stage report_p1 $PY -m lidc.plant report --phase 1
[ -f $R/report.md ] || { note "phase 1 report missing - phase 2 not started"; exit 1; }
for A in 0.04 0.08 0.16; do for S in 0 1 2; do
  stage cbm_p2_a${A}_s$S $PY -m lidc.plant cbm --phase 2 --level $A --seed $S && \
  stage audit_p2_a${A}_s$S $PY -m lidc.plant audit --phase 2 --level $A --seed $S
done; done
stage report_p2 $PY -m lidc.plant report --phase 2
note "ALL DONE"
