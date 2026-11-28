#!/usr/bin/env bash
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
${PYTHON:-python} -m jobs.final_test --split test > results/final_test/run_stdout.txt 2>&1
echo "EXIT $?" >> results/final_test/run_stdout.txt
