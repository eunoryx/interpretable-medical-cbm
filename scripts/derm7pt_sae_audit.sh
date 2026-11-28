#!/usr/bin/env bash
# Derm7pt SAE audit: SAE on frozen 512-d features (train + 30 augmented views + HAM10000 images, no labels),
# unit analysis, within-diagnosis check, concept-head attribution. Needs HAM10000_DIR.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; export PYTHONIOENCODING=utf-8
set -euo pipefail
: "${HAM10000_DIR:?set HAM10000_DIR (see configs/paths.env.example)}"
audit() {  # audit <backbone> <run-name> <label>
  $PY train_sae.py --extra-dir "$HAM10000_DIR" --backbone "$1" --resume
  $PY analyze_units.py --sae "checkpoints/sae/$1/sae_best.pt" --run-name "$2" --label "$3"
  $PY within_dx.py --run-name "$2"
}
# Study 1 classifier (seed 0 run name: ham10000) and classifier seeds 1, 2
$PY extract_features.py --what all --extra-dir "$HAM10000_DIR"
$PY train_sae.py --extra-dir "$HAM10000_DIR"
$PY analyze_units.py --sae checkpoints/sae_best.pt --run-name ham10000 --label "Study 1 classifier, train+aug30+HAM10000"
$PY within_dx.py --run-name ham10000
for S in 1 2; do audit clf/seed$S clf_seed$S "Study 1 classifier seed $S, train+aug30+HAM10000"; done
# CBM backbones
for R in joint_lam0.1_seed0 joint_lam0.1_seed1 joint_lam0.1_seed2 independent_seed0 independent_seed1 independent_seed2; do
  audit cbm/$R cbm_$R "CBM $R, train+aug30+HAM10000"
done
# Concept-head attribution
$PY concept_attribution.py
$PY concept_attribution.py --targets cbm_joint_seed1 cbm_joint_seed2 cbm_independent_seed1 cbm_independent_seed2 --summary-tag seeds12
$PY concept_attribution.py --targets study1_probe_seed1 study1_probe_seed2 --summary-tag clfseeds12
$PY attribution_seeds.py
$PY -m jobs.d7_clf_report               # results/derm7pt/sae_clf_seeds/report.md
