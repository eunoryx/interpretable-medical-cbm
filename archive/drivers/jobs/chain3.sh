#!/usr/bin/env bash
# Chain part 3: clean fp32 rerun of V5 seed 0 (see results/lidc/heads/v5_fp32/DEVIATIONS.md), after part 2 ends.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
R=results; LOGD=$R/chain_logs; LOG=$LOGD/driver_log.md; LOCK=$R/CHAIN.lock
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') | [part3] $*" >> "$LOG"; }
note "waiting for part 2 to end"
until grep -q "\[part2\] driver end" $LOG; do sleep 60; done
while [ -f $LOCK ] && kill -0 "$(cat $LOCK 2>/dev/null)" 2>/dev/null; do sleep 30; done
echo $$ > $LOCK; trap 'rm -f $LOCK' EXIT
note "driver start (pid $$)"
export HEADS_REPORT_DIR=$R/lidc/heads/v5_fp32
A=$R/lidc/heads/runs/_V5_seed0_chain_resumed; mkdir -p $A
[ -d $R/lidc/heads/runs/V5_seed0 ] && mv $R/lidc/heads/runs/V5_seed0 $A/
[ -f checkpoints/lidc/heads/V5_seed0.pt ] && mv checkpoints/lidc/heads/V5_seed0.pt $A/V5_seed0.pt
[ -d checkpoints/lidc/heads/_tmp/V5_seed0 ] && mv checkpoints/lidc/heads/_tmp/V5_seed0 $A/_tmp_V5_seed0
ok=0
for a in 1 2; do
  note "v5_seed0_clean: attempt $a"
  $PY -m lidc.heads train --variant V5 >> $LOGD/v5_seed0_clean.txt 2>&1 && [ -f $R/lidc/heads/runs/V5_seed0/result.json ] && { ok=1; break; }
  note "v5_seed0_clean: attempt $a failed"
done
if grep -q "resuming" $LOGD/v5_seed0_clean.txt; then note "WARNING: v5_seed0_clean resumed (should not happen)"; fi
if [ $ok = 1 ]; then
  note "v5_seed0_clean: done"
  $PY -m lidc.heads decide >> $LOGD/v5_decide_clean.txt 2>&1 && note "v5 decide (clean): done"
  if $PY -c "import json,sys;sys.exit(0 if json.load(open('$HEADS_REPORT_DIR/decision.json'))['combo'] else 1)"; then
    $PY -m lidc.heads train --variant COMBO >> $LOGD/heads_combo.txt 2>&1 && note "COMBO: done"; fi
  $PY -m lidc.heads report >> $LOGD/v5_report_clean.txt 2>&1 && note "v5 report (clean): done"
  echo "- $(date '+%F %T') | JOB 3 addendum: V5 seed 0 retrained cleanly from scratch (fp32); decide + report rerun | DONE | results/lidc/heads/v5_fp32/report.md" >> $R/CHAIN_PROGRESS.md
else
  echo "- $(date '+%F %T') | JOB 3 addendum: clean V5 seed 0 rerun | FAILED | $(grep -v -i warn $LOGD/v5_seed0_clean.txt | tail -1 | cut -c1-200)" >> $R/CHAIN_PROGRESS.md
fi
note "driver end"
