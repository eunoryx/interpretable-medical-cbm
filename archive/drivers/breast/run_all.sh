#!/usr/bin/env bash
# Full BrEaST run. Rerunning resumes: finished models / SAE settings / stages are skipped.
#   bash breast/run_all.sh train   # classifier + joint CBM (lambda sweep) + independent CBM, all 15 folds
#   bash breast/run_all.sh sae     # features + SAE + units + attribution, repeat 0 folds 0-4
cd "$(dirname "$0")/.."
case "$1" in
  train) for R in 0 1 2; do for F in 0 1 2 3 4; do
           bash breast/fold_pipeline.sh $R $F clf_only || exit 1; done; done; echo "ALL TRAIN DONE" ;;
  sae)   for F in 0 1 2 3 4; do bash breast/fold_pipeline.sh 0 $F || exit 1; done; echo "ALL SAE DONE" ;;
  *) echo "train | sae"; exit 1 ;;
esac
