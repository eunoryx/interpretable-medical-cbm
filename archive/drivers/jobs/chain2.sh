#!/usr/bin/env bash
# Chain part 2 (2026-11-28): JOB 6 (only if JOB 5 finished), then the JOB 7 progress line (job 7 = report of existing
# runs, already written). Waits for results/CHAIN.lock (part 1 = jobs 2 + 3) so only one GPU job runs at a time.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
R=results; LOGD=$R/chain_logs; mkdir -p $LOGD; LOG=$LOGD/driver_log.md; PROG=$R/CHAIN_PROGRESS.md; LOCK=$R/CHAIN.lock
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') | [part2] $*" >> "$LOG"; }
progress() { echo "- $(date '+%F %T') | $1 | $2 | $3" >> $PROG; }
note "waiting for lock"
while [ -f $LOCK ] && kill -0 "$(cat $LOCK 2>/dev/null)" 2>/dev/null; do sleep 60; done
echo $$ > $LOCK; trap 'rm -f $LOCK' EXIT
note "driver start (pid $$)"
if [ -f $R/lidc/power/report.md ]; then
  ok=0
  for a in 1 2; do
    note "j6_spatial: attempt $a"
    $PY -m jobs.spatial_sae >> $LOGD/j6_spatial.txt 2>&1 && [ -f $R/lidc/spatial_sae/report.md ] && { ok=1; note "j6_spatial: done"; break; }
    note "j6_spatial: attempt $a failed"; sleep 15
  done
  if [ $ok = 1 ]; then progress "JOB 6 spatial-map SAE audit" DONE "results/lidc/spatial_sae/report.md"
  else progress "JOB 6 spatial-map SAE audit" FAILED "$(grep -v -i warn $LOGD/j6_spatial.txt | tail -1 | cut -c1-200)"; fi
else progress "JOB 6 spatial-map SAE audit" SKIPPED "JOB 5 did not finish"; fi
progress "JOB 7 LIDC segmentation head" "DONE (existing B2 runs reported, nothing rebuilt)" "results/lidc/seghead/report.md"
note "driver end"
