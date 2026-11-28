#!/usr/bin/env bash
# LIDC-IDRI: metadata, CT download from TCIA with nodule cropping (DICOMs deleted after cropping), data report, gates.
# Long run (many hours) and needs a lot of temporary disk; see README.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
$PY -m lidc.meta
$PY -m lidc.meta_all
$PY -m lidc.stream_all                  # resumable
$PY -m lidc.datareport
$PY -m lidc.gates                        # exit code 3 = a pre-registered data gate failed
