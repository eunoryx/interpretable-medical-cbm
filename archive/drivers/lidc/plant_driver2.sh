#!/usr/bin/env bash
# LIDC plant chain, resumable + detached (2026-11-27). Same config.LIDC_PLANT and rules as plant_driver.sh.
# A stage whose output already exists is skipped without launching python. Each stage: 1 run + up to 3 resumes;
# a stage still failing is logged in DEVIATIONS.md and the chain continues. progress.md is rewritten after every stage.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
R=results/lidc/plant; mkdir -p $R/logs; LOG=$R/driver_log.md; PROG=$R/progress.md
echo $$ > $R/driver.pid
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') | $*" >> "$LOG"; }
P1L="0 0.02 0.04 0.08 0.16 0.32"; P2L="0.04 0.08 0.16"; CUR="starting"
progress() {
  local n1=0 a1=0 n2=0 a2=0
  for A in $P1L; do for S in 0 1 2; do [ -f $R/runs/p1_a${A}_seed$S/result.json ] && n1=$((n1+1)); [ -f $R/audit/p1_a${A}_seed$S/audits.csv ] && a1=$((a1+1)); done; done
  for A in $P2L; do for S in 0 1 2; do [ -f $R/runs/p2_a${A}_seed$S/result.json ] && n2=$((n2+1)); [ -f $R/audit/p2_a${A}_seed$S/audits.csv ] && a2=$((a2+1)); done; done
  { echo "# LIDC plant study - progress"; echo; echo "Updated: $(date '+%Y-%m-%d %H:%M:%S')  |  driver PID (bash): $$"; echo
    echo "- Phase 1: CBMs $n1/18, audits $a1/18, report: $([ -f $R/report.md ] && echo written || echo pending)"
    echo "- Phase 2: CBMs $n2/9, audits $a2/9, report: $(grep -q 'Phase 2' $R/report.md 2>/dev/null && echo written || echo pending)"
    echo "- Current / last stage: $CUR"; echo; echo "Last 8 log lines:"; echo '```'; tail -8 $LOG; echo '```'; } > $PROG; }
stage() { local name=$1 marker=$2; shift 2
  [ -f "$marker" ] && return 0
  CUR="$name (running since $(date '+%H:%M'))"; progress
  for a in 1 2 3 4; do
    "$@" >> "$R/logs/$name.txt" 2>&1 && [ -f "$marker" ] && { note "$name: done (attempt $a)"; CUR="$name done"; progress; return 0; }
    note "$name: attempt $a failed"; sleep 20; done
  echo "- $(date '+%F %H:%M'): stage $name failed 4 times (1 run + 3 resumes); skipped. Last lines: $(grep -v Warn $R/logs/$name.txt | tail -3 | tr '\n' ' ')" >> $R/DEVIATIONS.md
  CUR="$name FAILED (see DEVIATIONS.md)"; progress; return 1; }
note "driver2 start (resume; detached)"; progress
for A in $P1L; do for S in 0 1 2; do
  stage cbm_p1_a${A}_s$S $R/runs/p1_a${A}_seed$S/result.json $PY -m lidc.plant cbm --phase 1 --level $A --seed $S && \
  stage audit_p1_a${A}_s$S $R/audit/p1_a${A}_seed$S/audits.csv $PY -m lidc.plant audit --phase 1 --level $A --seed $S
done; done
stage report_p1 $R/report.md $PY -m lidc.plant report --phase 1
[ -f $R/report.md ] || { note "phase 1 report missing - phase 2 not started"; CUR="STOPPED: phase 1 report missing"; progress; exit 1; }
for A in $P2L; do for S in 0 1 2; do
  stage cbm_p2_a${A}_s$S $R/runs/p2_a${A}_seed$S/result.json $PY -m lidc.plant cbm --phase 2 --level $A --seed $S && \
  stage audit_p2_a${A}_s$S $R/audit/p2_a${A}_seed$S/audits.csv $PY -m lidc.plant audit --phase 2 --level $A --seed $S
done; done
[ -f $R/phase2_report.done ] || { CUR="report_p2"; progress
  $PY -m lidc.plant report --phase 2 >> $R/logs/report_p2.txt 2>&1 && touch $R/phase2_report.done && note "report_p2: done" || note "report_p2: failed"; }
note "ALL DONE"; CUR="ALL DONE"; progress
