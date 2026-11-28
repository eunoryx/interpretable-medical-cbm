# LIDC-IDRI final report (VAL only; test split never read)

Labelled nodules: train 870 (383 malignant), val 136 (60 malignant). Concepts after grouping: ['subtlety', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']. Joint lambda chosen: 0.1 (max mean val score over seeds).

## Malignancy (val, mean ± sd over 3 seeds)

```
                                           model   val_bal_acc       val_auc n_seeds
                            ResNet-18 classifier 0.846 ± 0.019 0.907 ± 0.018       3
                                 independent CBM 0.780 ± 0.008 0.866 ± 0.009       3
                            joint CBM lambda=0.1 0.865 ± 0.022 0.922 ± 0.009       3
                              joint CBM lambda=1 0.845 ± 0.020 0.913 ± 0.016       3
                             joint CBM lambda=10 0.831 ± 0.039 0.896 ± 0.012       3
                    probe on classifier features 0.828 ± 0.022 0.894 ± 0.015       3
                     probe on joint CBM features 0.853 ± 0.033 0.919 ± 0.002       3
TRUE concepts -> logistic regression (reference)         0.821         0.915       -
```

## Concepts (val balanced accuracy) vs the inter-reader ceiling (train+val)

```
      concept    values   chance joint_head_bal_acc indep_head_bal_acc probe_on_classifier  reader_pairwise_agreement  reader_kripp_alpha  reliable(joint mean-2SE > chance)
     subtlety [3, 4, 5] 0.333333      0.565 ± 0.025      0.545 ± 0.024       0.481 ± 0.033                   0.409431            0.372047                               True
calcification    [0, 1] 0.500000      0.954 ± 0.033      0.981 ± 0.006       0.804 ± 0.056                   0.928498            0.680489                               True
   sphericity [3, 4, 5] 0.333333      0.447 ± 0.018      0.448 ± 0.033       0.341 ± 0.032                   0.358018            0.252165                               True
       margin [3, 4, 5] 0.333333      0.544 ± 0.013      0.559 ± 0.021       0.441 ± 0.030                   0.407218            0.369213                               True
   lobulation [1, 2, 3] 0.333333      0.567 ± 0.016      0.555 ± 0.016       0.464 ± 0.075                   0.461015            0.335924                               True
  spiculation [1, 2, 3] 0.333333      0.618 ± 0.011      0.582 ± 0.046       0.487 ± 0.014                   0.544433            0.396780                               True
      texture    [4, 5] 0.500000      0.810 ± 0.019      0.791 ± 0.026       0.655 ± 0.023                   0.699353            0.569480                               True
```

Per-value val AUC of each head is in results/lidc/attribution/seed*/cells.csv (head_val_auc_this_value).

## SAE (rule fixed in advance: val FVU <= 0.20, sparsest wins)

```
          backbone  d_hidden    l1  val_fvu     val_l0  pool_size
  classifier_seed0      4096 0.001 0.195157 172.830882      27995
  classifier_seed1       512 0.001 0.104290 186.264706      27995
  classifier_seed2       512 0.001 0.109299 177.382353      27995
 independent_seed0      4096 0.001 0.190883 160.830882      27995
 independent_seed1      4096 0.001 0.197662 150.705882      27995
 independent_seed2      4096 0.001 0.199890 156.191176      27995
joint_lam0.1_seed0       512 0.001 0.130825 152.389706      27995
joint_lam0.1_seed1       512 0.001 0.134462 152.772059      27995
joint_lam0.1_seed2      4096 0.001 0.196058 137.904412      27995
```

## Unit analysis (val AUC >= 0.70 holds up; controls: label shuffle, within-malignancy-class shuffle)

```
          backbone     set  units_alive  n_holds_up  ctrl_n_holds_up_mean  ctrl_n_holds_up_p95  clsshuf_n_holds_up_mean  clsshuf_n_holds_up_p95  max_val_auc
  classifier_seed0    full         4096           0                 0.005                  0.0                    0.090                    1.00     0.684803
  classifier_seed0 grouped         4096           0                 0.015                  0.0                    0.120                    1.00     0.684803
  classifier_seed1    full          512          20                 0.305                  1.0                    2.060                    4.05     0.884303
  classifier_seed1 grouped          512          17                 0.585                  2.0                    2.050                    5.00     0.884303
  classifier_seed2    full          512          20                 0.350                  1.0                    2.210                    5.00     0.812383
  classifier_seed2 grouped          512          14                 0.565                  2.0                    2.635                    7.00     0.812383
 independent_seed0    full         4096          15                 0.005                  0.0                    0.025                    0.00     0.805503
 independent_seed0 grouped         4096          15                 0.010                  0.0                    0.050                    0.00     0.805503
 independent_seed1    full         4096          17                 0.000                  0.0                    0.005                    0.00     0.877423
 independent_seed1 grouped         4096          17                 0.020                  0.0                    0.040                    0.00     0.877423
 independent_seed2    full         4095           9                 0.010                  0.0                    0.035                    0.00     0.826141
 independent_seed2 grouped         4095           9                 0.010                  0.0                    0.045                    0.00     0.826141
joint_lam0.1_seed0    full          512          49                 0.285                  1.0                    1.490                    4.00     0.931207
joint_lam0.1_seed0 grouped          512          47                 0.515                  2.0                    1.905                    4.05     0.931207
joint_lam0.1_seed1    full          512          35                 0.195                  1.0                    1.435                    4.00     0.920888
joint_lam0.1_seed1 grouped          512          36                 0.495                  2.0                    1.695                    5.00     0.920888
joint_lam0.1_seed2    full         4096          10                 0.000                  0.0                    0.045                    0.00     0.785804
joint_lam0.1_seed2 grouped         4096          10                 0.010                  0.0                    0.010                    0.00     0.785804
```

## Attribution (top-5 by mean train contribution; 1000 firing-matched random sets; Bonferroni m = n_cells (12) x n_targets (3) = 36; threshold 0.05/36)

```
         target           label  seeds_tested  top5_val_auc  null_p95  passes_both  pass_auc  pass_ablation  top_units_firing_gt_half
cbm_independent calcification=1             3      0.720471  0.556030          0.0       3.0            0.0                  0.000000
cbm_independent    lobulation=2             3      0.499507  0.518040          0.0       0.0            0.0                  0.000000
cbm_independent    lobulation=3             3      0.562165  0.516601          1.0       3.0            1.0                  0.000000
cbm_independent        margin=3             3      0.533514  0.519444          0.0       0.0            0.0                  0.000000
cbm_independent        margin=4             3      0.511439  0.513125          0.0       0.0            0.0                  0.000000
cbm_independent    sphericity=3             3      0.500519  0.514410          0.0       0.0            0.0                  0.000000
cbm_independent    sphericity=5             3      0.547668  0.526756          1.0       1.0            1.0                  0.000000
cbm_independent   spiculation=2             3      0.500165  0.519600          0.0       0.0            0.0                  0.000000
cbm_independent   spiculation=3             3      0.578398  0.519337          0.0       3.0            0.0                  0.000000
cbm_independent      subtlety=3             3      0.513293  0.520563          0.0       0.0            0.0                  0.000000
cbm_independent      subtlety=4             3      0.501309  0.515151          0.0       0.0            0.0                  0.000000
cbm_independent       texture=4             3      0.556517  0.522042          0.0       2.0            0.0                  0.000000
      cbm_joint calcification=1             3      0.777611  0.575484          1.0       3.0            1.0                  0.000000
      cbm_joint    lobulation=2             3      0.506478  0.535397          0.0       0.0            0.0                  0.333333
      cbm_joint    lobulation=3             3      0.578466  0.549881          0.0       0.0            0.0                  0.000000
      cbm_joint        margin=3             3      0.583940  0.542624          0.0       2.0            0.0                  0.000000
      cbm_joint        margin=4             3      0.506136  0.528455          0.0       0.0            0.0                  0.000000
      cbm_joint    sphericity=3             3      0.529675  0.531015          0.0       0.0            0.0                  0.000000
      cbm_joint    sphericity=5             3      0.558391  0.530417          0.0       0.0            2.0                  0.000000
      cbm_joint   spiculation=2             3      0.518298  0.531645          0.0       0.0            1.0                  0.000000
      cbm_joint   spiculation=3             3      0.655742  0.567009          2.0       3.0            2.0                  0.000000
      cbm_joint      subtlety=3             3      0.554815  0.543278          0.0       1.0            0.0                  0.000000
      cbm_joint      subtlety=4             3      0.515392  0.529972          0.0       0.0            0.0                  0.333333
      cbm_joint       texture=4             3      0.623793  0.550833          1.0       2.0            1.0                  0.000000
   study1_probe calcification=1             3      0.638712  0.557205          1.0       3.0            1.0                  0.000000
   study1_probe    lobulation=2             3      0.502694  0.532668          0.0       0.0            0.0                  1.000000
   study1_probe    lobulation=3             3      0.507298  0.536066          0.0       0.0            0.0                  0.000000
   study1_probe        margin=3             3      0.517502  0.536103          0.0       0.0            2.0                  0.000000
   study1_probe        margin=4             3      0.482891  0.524222          0.0       0.0            0.0                  0.333333
   study1_probe    sphericity=3             3      0.512185  0.529261          0.0       0.0            0.0                  0.333333
   study1_probe    sphericity=5             3      0.515661  0.529745          0.0       0.0            0.0                  0.666667
   study1_probe   spiculation=2             3      0.498843  0.535175          0.0       0.0            0.0                  0.666667
   study1_probe   spiculation=3             3      0.497907  0.545039          0.0       0.0            1.0                  0.333333
   study1_probe      subtlety=3             3      0.524548  0.546876          0.0       0.0            1.0                  0.000000
   study1_probe      subtlety=4             3      0.495922  0.531820          0.0       0.0            0.0                  0.000000
   study1_probe       texture=4             3      0.534800  0.549256          0.0       0.0            1.0                  0.000000
```

Skipped cells (< 10 pos/neg in train or val): 0

## Hub units (in the top-5 of >= 3 cells, or firing on > 50% of train)

```
 seed          target  unit  n_cells  fire_frac      best_label
    0 cbm_independent  2302        4   0.094253   spiculation=3
    0 cbm_independent   149        3   0.021839   spiculation=3
    0 cbm_independent  2053        3   0.058621   spiculation=3
    0 cbm_independent  3618        3   0.078161       texture=4
    0    study1_probe  1259        5   0.079310       texture=4
    1 cbm_independent  4053        4   0.071264   spiculation=3
    1 cbm_independent  2043        3   0.074713   spiculation=3
    1 cbm_independent  2974        3   0.055172   spiculation=3
    1 cbm_independent  3800        3   0.063218       texture=4
    1       cbm_joint   449        4   0.225287        margin=3
    1       cbm_joint    85        3   0.248276       texture=4
    1       cbm_joint   224        3   0.235632       texture=4
    1       cbm_joint   155        1   0.506897 calcification=1
    1       cbm_joint   353        1   0.631034       texture=5
    1    study1_probe   141        2   0.570115       texture=4
    1    study1_probe   188        2   0.520690       texture=5
    1    study1_probe   190        1   0.542529    sphericity=5
    1    study1_probe   300        1   0.506897      subtlety=4
    1    study1_probe   334        1   0.527586 calcification=1
    1    study1_probe   503        1   0.532184 calcification=0
    2 cbm_independent  3756        5   0.059770        margin=3
    2 cbm_independent  1712        3   0.033333        margin=3
    2       cbm_joint  1492        7   0.079310       texture=4
    2       cbm_joint   330        5   0.059770       texture=4
    2       cbm_joint  1591        4   0.059770        margin=3
    2       cbm_joint   887        3   0.081609   spiculation=3
    2       cbm_joint  1699        3   0.081609   spiculation=3
    2       cbm_joint  3080        3   0.050575   spiculation=3
    2       cbm_joint  3554        3   0.040230        margin=3
    2    study1_probe   292        4   0.242529   spiculation=3
    2    study1_probe   203        1   0.525287        margin=4
    2    study1_probe   480        1   0.506897   spiculation=1
```

## Possible bugs / leaks (automatic checks + notes)

- none triggered by the automatic checks
- Concept labels and malignancy come from the SAME radiologists' ratings of the same nodule; concept-to-label dependence is partly rater-driven, not only image-driven.

## Deviations

# LIDC unattended run - deviations and judgement calls

Format: what / why / what I chose. Written as they happen (2026-11-23 onward).

1. **BrEaST resumed despite "don't start anything for BrEaST".**
   - What: the message before the unattended run said to pause BrEaST, remove it from the LIDC chain and start nothing for it. The unattended-run message (received after it) says step 4 waits for BrEaST to be *fully finished* (repeat-0 SAE, units, attribution, summary.py), with BrEaST keeping GPU priority.
   - Why: with BrEaST paused, step 4 could never be satisfied and the chain would deadlock; the later message is the operative one.
   - Chosen: BrEaST was paused cleanly first (r0f2 finished all stages; nothing started after it), then resumed for the two remaining folds (r0f3, r0f4) and summary.py; finished stages are skipped, nothing is redone. LIDC GPU work starts after BrEaST writes results/breast/DONE.

2. **SAE pool "excluded nodules" includes the < 3 mm clusters of train patients.**
   - What: the instruction lists excluded nodules as "(malignancy mean = 3, or fewer than 3 readers)"; clusters under 3 mm are also excluded by the inclusion rule.
   - Why: they are equally "nodules excluded by the rules above", unlabelled for this purpose, and from train patients only.
   - Chosen: pool = train crops + 30 views + every non-analysed cluster (mean 3, < 3 readers, or < 3 mm) of TRAIN-split patients. Val/test patients contribute nothing (asserted).

3. **Grouping-rule order of merges.**
   - What: when several values are below 10 at once, the rule does not say which merges first.
   - Chosen: merge the value with the smallest min(train, val) count first (ties -> lower value), then recount; repeat. Fixed in lidc/datareport.py before the report ran.

5. **Memory-guard stop at ~04:20 (RAM ~2.6 of 15.3 GB free; Chrome ~2 GB).**
   - What: Claude Code's memory guard stopped the background shell wrappers of the LIDC stream, the BrEaST finishing job, the LIDC driver and the read-only C: folder-size scan.
   - Effect: the scripts inside the wrappers kept running - BrEaST finished its repeat-0 SAE/units/attribution and went on to summary.py; the LIDC driver detected the stream was gone and resumed it from the resume log (stream restart 1 of 3). Nothing was restarted by hand, nothing was killed by hand.
   - Chosen: no manual restarts. The C: folder-size scan (read-only, not needed for any gate) is NOT restarted, to save memory; the data report will say "measurement not finished".
   - Robustness fix: lidc/datareport.py now de-duplicates crops_meta.csv rows (a kill between writing crop rows and the resume log can repeat rows; lidc/table.py already de-duplicated).

6. **Bug fixed: config.py unimportable after step 5 (~07:28).**
   - What: lidc/fix_cells.py wrote cells_fixed into config.py with json.dumps, so the boolean was written as JSON `false`; `import config` then failed (NameError), and the first training attempt crashed.
   - Chosen: replaced `false` with `False` on that line - a syntax fix only; every fixed value (reference values, 12 cells, m = 36, n_null = 1000) is unchanged and was computed before any model trained. fix_cells.py now writes repr(). The driver's stage retry resumed training (no restart from scratch; nothing had been trained).
   - Fixed values: reference = subtlety 5, calcification 0, sphericity 4, margin 5, lobulation 1, spiculation 1, texture 5; cells = 12; targets = 3; Bonferroni m = 36 (threshold 0.05/36 = 0.00139); n_null = 1,000 (smallest attainable p = 1/1001 = 0.000999 < 0.00139, so the fallback did not fire).


## Timing (driver log)

```
2026-11-23 04:03:21 | driver start; free C: 31G
2026-11-23 04:24:34 | stream not running and not finished -> resume 1
2026-11-23 07:27:38 | download + cropping finished
2026-11-23 07:27:38 | datareport: attempt 1
2026-11-23 07:28:31 | datareport: done
- [PASS] a: labelled train nodules >= 300: 870
- [PASS] a: malignant val nodules >= 40: 60
- [PASS] b: concepts surviving grouping >= 4: ['subtlety', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
- [PASS] c: free space on C: > 10 GB: 46.5
- [PASS] d: no exact-duplicate crop in both train and val: 0
2026-11-23 07:28:31 | all gates passed
2026-11-23 07:28:31 | BrEaST finished (or failed) -> LIDC GPU work starts
2026-11-23 07:28:36 | cells fixed: 
2026-11-23 07:28:37 | train: attempt 1
2026-11-23 07:29:11 | train: attempt 2
2026-11-23 08:11:39 | train: done
2026-11-23 08:11:39 | sae_classifier_seed0: attempt 1
2026-11-23 08:21:55 | sae_classifier_seed0: done
2026-11-23 08:21:55 | units_classifier_seed0: attempt 1
2026-11-23 08:22:05 | units_classifier_seed0: done
2026-11-23 08:22:05 | sae_joint_lam0.1_seed0: attempt 1
2026-11-23 08:32:21 | sae_joint_lam0.1_seed0: done
2026-11-23 08:32:21 | units_joint_lam0.1_seed0: attempt 1
2026-11-23 08:32:38 | units_joint_lam0.1_seed0: done
2026-11-23 08:32:38 | sae_independent_seed0: attempt 1
2026-11-23 08:42:59 | sae_independent_seed0: done
2026-11-23 08:42:59 | units_independent_seed0: attempt 1
2026-11-23 08:43:12 | units_independent_seed0: done
2026-11-23 08:43:12 | attribution_seed0: attempt 1
2026-11-23 08:43:43 | attribution_seed0: done
2026-11-23 08:43:43 | sae_classifier_seed1: attempt 1
2026-11-23 08:59:59 | sae_classifier_seed1: done
2026-11-23 08:59:59 | units_classifier_seed1: attempt 1
2026-11-23 09:00:13 | units_classifier_seed1: done
2026-11-23 09:00:13 | sae_joint_lam0.1_seed1: attempt 1
2026-11-23 09:16:32 | sae_joint_lam0.1_seed1: done
2026-11-23 09:16:33 | units_joint_lam0.1_seed1: attempt 1
2026-11-23 09:16:51 | units_joint_lam0.1_seed1: done
2026-11-23 09:16:51 | sae_independent_seed1: attempt 1
2026-11-23 09:33:07 | sae_independent_seed1: done
2026-11-23 09:33:07 | units_independent_seed1: attempt 1
2026-11-23 09:33:21 | units_independent_seed1: done
2026-11-23 09:33:21 | attribution_seed1: attempt 1
2026-11-23 09:33:44 | attribution_seed1: done
2026-11-23 09:33:44 | sae_classifier_seed2: attempt 1
2026-11-23 09:50:05 | sae_classifier_seed2: done
2026-11-23 09:50:05 | units_classifier_seed2: attempt 1
2026-11-23 09:50:19 | units_classifier_seed2: done
2026-11-23 09:50:19 | sae_joint_lam0.1_seed2: attempt 1
2026-11-23 10:06:33 | sae_joint_lam0.1_seed2: done
2026-11-23 10:06:33 | units_joint_lam0.1_seed2: attempt 1
2026-11-23 10:06:47 | units_joint_lam0.1_seed2: done
2026-11-23 10:06:47 | sae_independent_seed2: attempt 1
2026-11-23 10:23:04 | sae_independent_seed2: done
2026-11-23 10:23:04 | units_independent_seed2: attempt 1
2026-11-23 10:23:16 | units_independent_seed2: done
2026-11-23 10:23:16 | attribution_seed2: attempt 1
2026-11-23 10:23:44 | attribution_seed2: done
2026-11-23 10:23:44 | final_report: attempt 1

```
## Analyst notes (added after the automatic report; no numbers changed)

- **Seed-stable result:** only one attribution cell passes BOTH tests (Bonferroni 0.05/36) in more than one seed: joint CBM, spiculation = 3 (2 of 3 seeds; it passes the AUC test in 3/3). Calcification = 1 passes the AUC test in 3/3 seeds for every target (top-5 val AUC 0.78 joint, 0.72 independent, 0.64 probe) but the ablation test in only 1/3 - the units match calcification but the heads do not depend on them alone. Nothing passes both tests in all 3 seeds.
- **Dictionary size drives unit counts.** The fixed rule picked 4,096-unit SAEs for 4 of 9 backbones (classifier s0, independent s0-s2, joint s2); those sit right at the FVU limit (0.191-0.200) and show far fewer units holding up (0-17) than the 512-unit SAEs (20-49). Comparisons of unit counts across backbones are confounded by this; no rule was changed.
- **Units vs controls:** every backbone's count of units holding up is far above the label-shuffle control (p95 0-1) and the within-malignancy-class shuffle control (p95 0-5), except classifier s0 (0 units). Joint CBM: 49 / 35 / 10; independent: 15 / 17 / 9; classifier: 0 / 20 / 20. Joint units mostly match calcification, texture and spiculation = 3; their within-class tests pass (95 of 97 val cells in seed 0).
- **Hub units:** 10 top-5 units fire on > 50% of train (seeds 1-2 only; mostly in the Study 1 probe target, plus joint units 155 and 353 in seed 1). They are flagged; none is in a cell that passes both tests.
- **"Reliable" concept flag is weak:** every concept clears "joint mean - 2 SE > chance", including sphericity (0.447 vs chance 0.333) whose reader ceiling is the lowest (Krippendorff alpha 0.25). Calcification (0.954; alpha 0.68) and texture (0.810; alpha 0.57) are the only concepts learned well; spiculation (0.618) is moderate.
- **Bugs / leaks found:** (1) config.py import failure after step 5 (JSON `false`), fixed before any model trained (DEVIATIONS 6); (2) this report was first written in cp1252 (garbled "±"), re-encoded to UTF-8. No leak signals: no cross-split exact or near duplicates (max cross-split cosine 0.94 = within-train p99); scanner and slice thickness balanced between benign and malignant; classifier val AUC 0.91 is plausible for LIDC. One within-split exact-duplicate crop exists (same split, harmless). Structural caveat: concepts and malignancy come from the same radiologists' ratings.
- **Data report gaps:** the "10 largest folders on C:" list is incomplete (the scan was stopped by the memory guard before reaching Users/Windows).
- **Timing:** download + cropping 03:38-07:27 (~3 h 50 min incl. one memory-guard stop); data report + gates 07:27-07:28; training (15 models + features) 07:29-08:11 (42 min, after one crash from the config bug); 9 SAE sweeps + units + attribution 08:11-10:23 (~2 h 12 min); final report 10:23. Total ~6 h 45 min.
