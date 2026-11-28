#!/usr/bin/env bash
# Unattended chain (2026-11-28, user spec). Usage: bash jobs/chain.sh <part>   (part = gpu1 | gpu2)
# One driver at a time: waits for results/CHAIN.lock to be free (a lock whose PID is dead is taken over).
# Each stage: skipped if its marker exists; otherwise up to 2 attempts. A job fails if a stage fails twice;
# the chain then goes on with the next job. Train/val only; test never read.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
R=results; LOGD=$R/chain_logs; mkdir -p $LOGD; LOG=$LOGD/driver_log.md; PROG=$R/CHAIN_PROGRESS.md; LOCK=$R/CHAIN.lock
PART=$1
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') | [$PART] $*" >> "$LOG"; }
while [ -f $LOCK ] && kill -0 "$(cat $LOCK 2>/dev/null)" 2>/dev/null && [ "$(cat $LOCK)" != "$$" ]; do sleep 60; done
echo $$ > $LOCK; trap 'rm -f $LOCK' EXIT
note "driver start (pid $$)"
JOBFAIL=""
stage() { local name=$1 marker=$2; shift 2
  [ -e "$marker" ] && return 0
  for a in 1 2; do
    note "$name: attempt $a"
    "$@" >> "$LOGD/$name.txt" 2>&1 && [ -e "$marker" ] && { note "$name: done"; return 0; }
    note "$name: attempt $a failed"; sleep 15; done
  JOBFAIL="$JOBFAIL $name: $(grep -v -i warn $LOGD/$name.txt | grep -v '^\s*$' | tail -1 | cut -c1-200);"; return 1; }
progress() { echo "- $(date '+%F %T') | $1 | $2 | $3" >> $PROG; }
endjob() { local job=$1 out=$2
  if [ -z "$JOBFAIL" ]; then progress "$job" DONE "$out"; else progress "$job" FAILED "$JOBFAIL"; fi; JOBFAIL=""; }

# NaN rule for plant CBMs: if the log shows NaN, rerun once from scratch in fp32 and note it.
plant_cbm() { local A=$1 S=$2 n=p2_a${1}_seed$2
  $PY -m lidc.plant cbm --phase 2 --level $A --seed $S && return 0
  if grep -q -i "nan" $LOGD/cbm_p2_a${A}_s$S.txt; then
    [ -d checkpoints/lidc/plant/_tmp/$n ] && mv checkpoints/lidc/plant/_tmp/$n checkpoints/lidc/plant/_tmp/${n}_nan_amp
    [ -f results/lidc/plant/runs/$n/train_log_partial.csv ] && mv results/lidc/plant/runs/$n/train_log_partial.csv results/lidc/plant/runs/$n/train_log_partial_nan_amp.csv
    echo "- $(date '+%F %H:%M'): $n gave NaN under AMP; rerun from scratch in fp32 (user NaN rule)." >> results/lidc/plant/phase2_complete/DEVIATIONS.md
    PLANT_FP32=1 $PY -m lidc.plant cbm --phase 2 --level $A --seed $S; return $?
  fi; return 1; }

if [ "$PART" = gpu1 ]; then
  # ---------------- JOB 2: Derm7pt SAE audit, classifier seeds 1 and 2
  for S in 1 2; do
    stage j2_sae_s$S checkpoints/sae/clf/seed$S/sae_best.pt $PY train_sae.py --extra-dir "$HAM10000_DIR" --backbone clf/seed$S --resume || continue
    stage j2_units_s$S $R/units/clf_seed$S/run_info.json bash -c "rm -rf $R/units/clf_seed$S; $PY analyze_units.py --sae checkpoints/sae/clf/seed$S/sae_best.pt --run-name clf_seed$S --label 'Study 1 classifier seed $S, train+aug30+HAM10000'" || continue
    stage j2_withindx_s$S $R/units/clf_seed$S/within_dx/run_info.json bash -c "rm -rf $R/units/clf_seed$S/within_dx; $PY within_dx.py --run-name clf_seed$S"
  done
  [ -z "$JOBFAIL" ] && stage j2_attribution $R/attribution/summary_cells_clfseeds12.csv bash -c \
    "[ -f $R/attribution/summary_cells_clfseeds12.csv ] || rm -rf $R/attribution/study1_probe_seed1 $R/attribution/study1_probe_seed2; $PY concept_attribution.py --targets study1_probe_seed1 study1_probe_seed2 --summary-tag clfseeds12"
  [ -z "$JOBFAIL" ] && stage j2_report $R/derm7pt/sae_clf_seeds/report.md $PY -m jobs.d7_clf_report
  endjob "JOB 2 Derm7pt SAE audit classifier seeds 1-2" "results/derm7pt/sae_clf_seeds/report.md"

  # ---------------- JOB 3c: plant phase 2 + V5 fp32
  export PLANT_REPORT_DIR=$R/lidc/plant/phase2_complete HEADS_REPORT_DIR=$R/lidc/heads/v5_fp32
  mkdir -p $PLANT_REPORT_DIR $HEADS_REPORT_DIR
  for A in 0.04 0.08 0.16; do for S in 0 1 2; do
    stage cbm_p2_a${A}_s$S $R/lidc/plant/runs/p2_a${A}_seed$S/result.json plant_cbm $A $S && \
    stage audit_p2_a${A}_s$S $R/lidc/plant/audit/p2_a${A}_seed$S/audits.csv $PY -m lidc.plant audit --phase 2 --level $A --seed $S
  done; done
  miss=""; for A in 0.04 0.08 0.16; do for S in 0 1 2; do
    [ -f $R/lidc/plant/audit/p2_a${A}_seed$S/audits.csv ] || miss="$miss p2_a${A}_s$S"; done; done
  [ -z "$miss" ] && stage plant_p2_report $PLANT_REPORT_DIR/report.md $PY -m lidc.plant report --phase 2
  [ -n "$miss" ] && JOBFAIL="$JOBFAIL plant phase 2 missing:$miss;"
  if [ ! -f $R/lidc/heads/runs/V5_seed2/result.json ]; then
    # the empty leftovers of the killed 2026-11-27 attempt (no epoch ever finished) are moved aside, not deleted
    if [ -d $R/lidc/heads/runs/V5_seed0 ] && [ -z "$(ls -A $R/lidc/heads/runs/V5_seed0)" ]; then rmdir $R/lidc/heads/runs/V5_seed0; fi
  fi
  stage v5_fp32_train $R/lidc/heads/runs/V5_seed2/result.json $PY -m lidc.heads train --variant V5
  if grep -q "Input contains NaN" $LOGD/v5_fp32_train.txt 2>/dev/null; then
    echo "- $(date '+%F %H:%M'): V5 diverged to NaN in fp32 -> V5 FAILED (pre-declared)." >> $HEADS_REPORT_DIR/DEVIATIONS.md; fi
  stage v5_decide $HEADS_REPORT_DIR/decision.json $PY -m lidc.heads decide
  if [ -f $HEADS_REPORT_DIR/decision.json ] && $PY -c "import json,sys;sys.exit(0 if json.load(open('$HEADS_REPORT_DIR/decision.json'))['combo'] else 1)"; then
    stage heads_combo $R/lidc/heads/runs/COMBO_seed2/result.json $PY -m lidc.heads train --variant COMBO; fi
  stage v5_report $HEADS_REPORT_DIR/report.md $PY -m lidc.heads report
  endjob "JOB 3 plant phase 2 + V5 fp32" "results/failures.md; results/lidc/plant/phase2_complete/report.md; results/lidc/heads/v5_fp32/report.md"
fi

if [ "$PART" = gpu2 ]; then
  # ---------------- JOB 5: SAE audit power diagnostics (added analysis)
  stage j5_power $R/lidc/power/report.md $PY -m jobs.power
  endjob "JOB 5 SAE audit power diagnostics" "results/lidc/power/report.md"
  # ---------------- JOB 6: spatial SAE (only if JOB 5 finished)
  if [ -f $R/lidc/power/report.md ]; then
    stage j6_spatial $R/lidc/spatial_sae/report.md $PY -m jobs.spatial_sae
    endjob "JOB 6 spatial-map SAE audit" "results/lidc/spatial_sae/report.md"
  else progress "JOB 6 spatial-map SAE audit" SKIPPED "JOB 5 did not finish"; fi
fi
note "driver end"
