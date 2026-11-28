# Chain summary (2026-11-28, all post hoc; train/val only, test split never read)

**Every job finished:** jobs 1-6 DONE, job 7 DONE by reporting the existing runs (nothing rebuilt); nothing FAILED.
Order deviation: jobs 4 and 5 ran on the CPU while job 2 used the GPU. Full log: `results/CHAIN_PROGRESS.md`, `results/chain_logs/`.

| job | status | 3 key numbers | report |
|---|---|---|---|
| 1 Derm7pt re-score | DONE | val AUC (macro OvR): joint λ=0.1 **0.891**, classifier **0.863**, true-concepts LR **0.820** (bal. acc. 0.584 / 0.580 / 0.535, re-score = saved exactly) | `derm7pt/rescore/report.md` |
| 2 Derm7pt SAE audit, classifier seeds 1-2 | DONE | units holding up 6 / 4 / 5 (shuffle p95 1); cells passing both 3 / 3 / 4 of 12; **0** cells pass in all 3 seeds | `derm7pt/sae_clf_seeds/report.md` |
| 3 failures + plant phase 2 + V5 | DONE | cause = two drivers at once (plant) and a killed process (V5), not memory; phase 2 a=0.16: trained-512 detection **0.78** vs random **0.00** (target 0.80 missed); V5 clean fp32: malignancy bal. acc. **0.815** (drop 0.050), no concept improves → nothing passes, V1-V5 | `failures.md`, `lidc/plant/phase2_complete/report.md`, `lidc/heads/v5_fp32/report.md` |
| 4 leakage vs mismatch | DONE | H1 (new layer, true one-hot) **0.815** → mismatch rule MET; soft − H2 ≥ 0.03 in **0/3** seeds → leakage rule NOT MET; H2 (hard predicted) **0.859** > true concepts 0.815 (observation) | `lidc/hard_dx/report.md` |
| 5 audit power diagnostics | DONE | trained-4096: **0/12** audits have any P-tracking unit; trained-512 detection **0.25 → 0.67** from k=5 to k=10; probe-direction ablation cuts head-P margin **1.2-2.6** vs ≤ 0.07 for random directions | `lidc/power/report.md` |
| 6 spatial-map SAE | DONE | trained-512 detection **1.00** (pooled 0.25); trained-4096 **0.67** (pooled 0.00); random decoder **0.17** at both sizes | `lidc/spatial_sae/report.md` |
| 7 segmentation head | DONE (existing B2 reported, not rebuilt) | Dice μ=1 **0.808** (chosen by your rule) / μ=0.1 0.734; **0** of 5 target concepts helped; malignancy drop **0.013** at μ=1 → does not succeed | `lidc/seghead/report.md` |

## Deviations to know about
- **V5 seed 0** first resumed from a leftover 27-11 epoch-1 state. It was moved to `lidc/heads/runs/_V5_seed0_chain_resumed/` and retrained cleanly in fp32. The decision and report were rerun with it (`lidc/heads/v5_fp32/DEVIATIONS.md`). The clean result has the same verdict as the provisional one.
- **Job 6 SAE pool:** train + extra-pool positions only. The 30 augmented views were left out for RAM. Epochs were scaled to match the pooled SAE's number of optimiser steps. Dead-unit resampling ranks error on a 20k subsample.
- **Code changes for the chain (existing behaviour kept as default):**
  - a `clf/seedN` backbone kind in `backbones.py`;
  - redirect of report/decision outputs via environment variables, plus an fp32 switch, in `lidc/plant.py` and `lidc/heads.py`;
  - V5 gradient accumulation (not needed in the end: batch 32 fit).

## Things for you to decide
1. **Spatial SAE (job 6) is the first audit setting that reaches 0.80 detection with trained > random.**
   - Is it the new default audit, and should it be applied to the real LIDC concepts and to Derm7pt/BrEaST?
   - Caveats:
     - the planted pattern is a small local patch, which favours max-over-positions;
     - the pool differs from the pooled SAE (no augmented views);
     - the result is on phase-1 runs only.
   - Phase-2 eligible runs (a=0.16) would be the natural next check.
2. **Leakage.**
   - Job 4 shows that most of the oracle drop was input mismatch, not soft-probability leakage.
   - It also shows that the heads' hard predictions carry more malignancy information than the true concepts.
   - Decide whether that "concept heads absorb malignancy" finding is worth a pre-registered test of its own (for example, the same comparison within benign / within malignant nodules).
3. **Job 7 gaps:** IoU, the centred-blob baseline Dice and clevel=0.5 masks were never computed. Say if you want them, as a cheap CPU job on the saved masks.
4. **Real-concept null results** remain uninformative under the pooled audit (low power). Re-reading them needs a spatial-SAE rerun on the real concepts (decision 1).
