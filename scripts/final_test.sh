#!/usr/bin/env bash
# Final test run: the single read of the test split. It has already been run (2026-11-28) and the script refuses
# to run on test again (results/final_test/TEST_READ.log exists). The val dry run can still be used.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
$PY -m jobs.final_test --split val      # dry run on val; must reproduce the saved val numbers
# $PY -m jobs.final_test --freeze       # writes results/FINAL_TEST_FREEZE.md (checkpoint and code hashes)
# $PY -m jobs.final_test --split test   # the one test read (refused now)
# $PY -m jobs.final_report              # results/final_test/report_tables.md
