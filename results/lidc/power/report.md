# Why the planted-signal SAE audit has low power (ADDED ANALYSIS, post hoc; chain job 5)

**Scope.** Phase-1 rules and results are unchanged. Plan and verdict rule are in `config.LIDC_POWER`, written before running. Train/val only; test not read.
Eligible CBMs (head P >= 0.90): a=0.16 seed 0 (0.911), a=0.32 seed 0 (0.993), a=0.32 seed 1 (0.993), a=0.32 seed 2 (0.977). That gives 4 CBMs × 3 SAE seeds = 12 audits per SAE size and kind.

**Definitions.**
- "tracks": at least one of the top-k units passes the phase-1 unit test with best label planted=1.
- "reliance": both firing-matched null tests pass at 0.05/39.
- "detected": tracks AND reliance.
- "any unit tracks": at least one unit anywhere in the dictionary tracks P.

## a + b) Tracking vs reliance, by k

| size | kind | k | audits | any_unit_tracks | tracks | reliance | detected | top_share |
|---|---|---|---|---|---|---|---|---|
| 512 | random | 5 | 12 | 1.000 | 0.583 | 0.167 | 0.083 | 0.092 |
| 512 | random | 10 | 12 | 1.000 | 0.750 | 0.083 | 0.000 | 0.159 |
| 512 | random | 25 | 12 | 1.000 | 0.917 | 0.333 | 0.250 | 0.315 |
| 512 | random | 50 | 12 | 1.000 | 1.000 | 0.250 | 0.250 | 0.498 |
| 512 | trained | 5 | 12 | 0.833 | 0.750 | 0.333 | 0.250 | 0.085 |
| 512 | trained | 10 | 12 | 0.833 | 0.833 | 0.667 | 0.667 | 0.149 |
| 512 | trained | 25 | 12 | 0.833 | 0.833 | 0.667 | 0.583 | 0.298 |
| 512 | trained | 50 | 12 | 0.833 | 0.833 | 0.750 | 0.583 | 0.483 |
| 4096 | random | 5 | 12 | 0.833 | 0.333 | 0.083 | 0.083 | 0.027 |
| 4096 | random | 10 | 12 | 0.833 | 0.667 | 0.083 | 0.083 | 0.046 |
| 4096 | random | 25 | 12 | 0.833 | 0.833 | 0.083 | 0.083 | 0.093 |
| 4096 | random | 50 | 12 | 0.833 | 0.833 | 0.083 | 0.083 | 0.154 |
| 4096 | trained | 5 | 12 | 0.000 | 0.000 | 0.000 | 0.000 | 0.017 |
| 4096 | trained | 10 | 12 | 0.000 | 0.000 | 0.000 | 0.000 | 0.031 |
| 4096 | trained | 25 | 12 | 0.000 | 0.000 | 0.000 | 0.000 | 0.064 |
| 4096 | trained | 50 | 12 | 0.000 | 0.000 | 0.000 | 0.000 | 0.109 |


## c) Linear probe without an SAE (val)

Each row ablates the probe's direction from the val features. The null ablates 50 random directions; "null max" is the largest null drop.

| level | cbm_seed | headP_bal_acc | probe_val_bal_acc | probe_drop_bal_acc | null_drop_bal_acc_max | probe_drop_margin | null_drop_margin_max | cos_headP_weight_vs_probe | probe_carries_P |
|---|---|---|---|---|---|---|---|---|---|
| 0.160 | 0 | 0.911 | 0.920 | 0.026 | 0.000 | 1.225 | 0.056 | 0.640 | True |
| 0.320 | 0 | 0.993 | 0.986 | 0.115 | 0.007 | 2.452 | 0.068 | 0.780 | True |
| 0.320 | 1 | 0.993 | 0.993 | 0.189 | 0.000 | 2.560 | 0.049 | 0.778 | True |
| 0.320 | 2 | 0.977 | 0.984 | 0.082 | 0.000 | 1.772 | 0.017 | 0.687 | True |


## d) Verdict (rule in config, first matching line wins)

- 512 units, random: **the SAE/attribution: units track P but the reliance test fails**
- 512 units, trained: **the SAE/attribution: units track P but the reliance test fails**
- 4096 units, random: **the SAE/attribution: units track P but the reliance test fails**
- 4096 units, trained: **the SAE: its units do not track P (even among the top 50)**

**Where the first P-tracking unit ranks in margin importance** (median over audits, NaN = none tracks):

- 512 units, random: 4.5
- 512 units, trained: 3.0
- 4096 units, random: 7.0
- 4096 units, trained: nan

## In plain words

1. **For the 4096-unit trained SAE, the dictionary is the problem.** No unit anywhere in the dictionary tracks P, in any of the 12 audits. The signal is split across many units that each correlate only weakly with P, so no top-k choice can rescue it.

2. **For the 512-unit trained SAE, the test is too strict.**
   - P-tracking units exist in 10 of 12 audits, and they rank near the top (median rank 3).
   - With top-5, the reliance test passes in only 4 of 12 audits, because the top 5 units carry just 8.5% of the head-P margin.
   - With 10 units, detection rises from 0.25 to 0.67, but it never reaches 0.80.

3. **A linear probe finds P without any SAE.**
   - In all 4 CBMs, removing the probe's single direction lowers head P far more than any of the 50 random directions: the margin drops by 1.2–2.6 versus at most 0.07.
   - The balanced-accuracy drop is smaller, 0.03–0.19. Head P also reads P from directions beyond this one.

4. **A random-decoder SAE "tracks" P too.**
   - It does so in up to 100% of audits at k=50. P is a strong linear signal, so random units that happen to overlap it pass the unit test.
   - So a P-tracking unit on its own is weak evidence. The reliance test is what separates trained from random, and only at 512 units with k ≥ 10 (0.67–0.75 vs 0.08–0.33).
