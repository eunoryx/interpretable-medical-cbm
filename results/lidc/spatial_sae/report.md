# Planted-signal audit with an SAE on layer4 spatial positions (ADDED ANALYSIS, post hoc; chain job 6)

**Setup.** The plan is in `config.LIDC_SPATIAL`, written before running. Train/val only; test not read.
- CBMs: the eligible phase-1 runs, a=0.16 seed 0 and a=0.32 seeds 0-2.
- SAE vectors: the 7×7 = 49 layer4 positions of each training and extra-pool image (the 30 augmented views are left out because of RAM).
- Unit activation per image: max over positions (unit test and AUC null). Margin attribution and ablation use the mean over positions, which is exact.
- Top-5 units, Bonferroni 0.05/39, same definitions as phase 1. The pooled numbers are the phase-1 audits at k=5.

## l1 chosen per CBM and size (sparsest val L0 with val FVU <= 0.20, trained SAE seed 0)

| run | d_hidden | l1 | val_fvu | val_l0 | epochs | n_pool_vectors |
|---|---|---|---|---|---|---|
| p1_a0.32_seed2 | 4096 | 0.001 | 0.162 | 160.643 | 60 | 92855 |
| p1_a0.32_seed1 | 4096 | 0.001 | 0.175 | 161.392 | 60 | 92855 |
| p1_a0.32_seed0 | 4096 | 0.001 | 0.169 | 163.108 | 60 | 92855 |
| p1_a0.32_seed2 | 512 | 0.001 | 0.113 | 167.541 | 60 | 92855 |
| p1_a0.16_seed0 | 4096 | 0.001 | 0.177 | 169.678 | 60 | 92855 |
| p1_a0.32_seed1 | 512 | 0.001 | 0.116 | 171.093 | 60 | 92855 |
| p1_a0.32_seed0 | 512 | 0.001 | 0.115 | 171.505 | 60 | 92855 |
| p1_a0.16_seed0 | 512 | 0.001 | 0.117 | 176.914 | 60 | 92855 |


## Detection of head P: spatial SAE vs pooled SAE (rate over 4 CBMs × 3 SAE seeds = 12 audits)

| size | kind | audits | any_unit_tracks | tracks | reliance | detected | val_fvu | top5_share | pooled_tracks | pooled_reliance | pooled_detected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | random | 12 | 1.000 | 1.000 | 0.167 | 0.167 | 0.458 | 0.092 | 0.583 | 0.167 | 0.083 |
| 512 | trained | 12 | 1.000 | 1.000 | 1.000 | 1.000 | 0.115 | 0.205 | 0.750 | 0.333 | 0.250 |
| 4096 | random | 12 | 1.000 | 1.000 | 0.167 | 0.167 | 0.141 | 0.035 | 0.333 | 0.083 | 0.083 |
| 4096 | trained | 12 | 1.000 | 1.000 | 0.667 | 0.667 | 0.171 | 0.107 | 0.000 | 0.000 | 0.000 |


- 512 units, random: spatial 0.17 vs pooled 0.08 (tracks 1.00 vs 0.58; reliance 0.17 vs 0.17)
- 512 units, trained: spatial 1.00 vs pooled 0.25 (tracks 1.00 vs 0.75; reliance 1.00 vs 0.33)
- 4096 units, random: spatial 0.17 vs pooled 0.08 (tracks 1.00 vs 0.33; reliance 0.17 vs 0.08)
- 4096 units, trained: spatial 0.67 vs pooled 0.00 (tracks 1.00 vs 0.00; reliance 0.67 vs 0.00)
- 512 units: trained beats random (1.00 vs 0.17); the 0.80 target is reached.
- 4096 units: trained beats random (0.67 vs 0.17); the 0.80 target is not reached.
