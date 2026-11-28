#!/usr/bin/env bash
# One-time fp32 rerun of heads-study V5 (config.LIDC_HEADS v5_rerun), then decide + report. Detached.
# A NaN divergence = V5 failed (no further attempts). Any other crash (e.g. memory) = resume, up to 3 times.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
R=results/lidc/heads; LOG=$R/driver_log.md; echo $$ > $R/v5_driver.pid
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') | $*" >> "$LOG"; }
note "V5 fp32 rerun: start"
ok=0
for a in 1 2 3 4; do
  $PY -m lidc.heads train --variant V5 >> $R/logs/train_V5_fp32.txt 2>&1 && { ok=1; note "V5 fp32: done (attempt $a)"; break; }
  if grep -q "Input contains NaN" $R/logs/train_V5_fp32.txt; then
    note "V5 fp32: diverged to NaN again -> V5 reported as failed"
    echo "- $(date '+%F %H:%M'): V5 fp32 rerun diverged to NaN; V5 reported as FAILED (no further attempts, as pre-declared)." >> $R/DEVIATIONS.md; break; fi
  note "V5 fp32: attempt $a crashed (not NaN) -> resume"; sleep 30
done
[ $ok = 0 ] && ! grep -q "diverged to NaN" $R/DEVIATIONS.md && echo "- $(date '+%F %H:%M'): V5 fp32 rerun crashed 4 times; V5 reported as FAILED." >> $R/DEVIATIONS.md
$PY -m lidc.heads decide >> $R/logs/decide.txt 2>&1
if $PY -c "import json,sys;sys.exit(0 if json.load(open('$R/decision.json'))['combo'] else 1)"; then
  note "a variant passed -> COMBO run"; $PY -m lidc.heads train --variant COMBO >> $R/logs/train_COMBO.txt 2>&1
fi
$PY -m lidc.heads report >> $R/logs/report.txt 2>&1 && note "heads report written (incl. V5)"
note "V5 driver: ALL DONE"
