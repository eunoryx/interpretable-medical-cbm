<!-- Redacted copy of results/lidc/plant/report.md: local absolute paths replaced by <PROJECT_ROOT> / <PYTHON_ENV>. Nothing else changed. The original file is kept unmodified on the author's machine. -->

# LIDC planted-signal audit power study (SECONDARY, POST HOC)

Pre-registered in `config.LIDC_PLANT` before anything ran. Primary results untouched. Train/val only; test never read.
This is a calibration of our own audit on a planted signal. It is not a claim of a new method.

## Phase 1: planted P independent of everything

### Sanity (primary joint baseline malignancy bal acc 0.865)

Head P val balanced accuracy per CBM seed (0 / 1 / 2); eligible = head P >= 0.90.

```
 level        head_P_bal_acc  eligible  dx_bal_acc  dx_auc  dx_drop_vs_primary  FLAG dx drop > 0.02
 0.000 0.479 / 0.491 / 0.411         0       0.855   0.929               0.010                False
 0.020 0.463 / 0.458 / 0.521         0       0.843   0.910               0.022                 True
 0.040 0.426 / 0.454 / 0.541         0       0.864   0.916               0.001                False
 0.080 0.530 / 0.466 / 0.498         0       0.868   0.919              -0.003                False
 0.160 0.911 / 0.888 / 0.818         1       0.849   0.914               0.015                False
 0.320 0.993 / 0.993 / 0.977         3       0.856   0.911               0.008                False
```

### Detection of head P (detected audits / audits of eligible CBM runs; 1 audit = CBM seed x SAE seed)

```
 level  size  eligible_audits  det_trained  det_random  det_consensus_trained  top5_share_trained  top5_share_random  det_trained_all_runs_incl_ineligible
 0.000   512                0          NaN         NaN                    NaN               0.074              0.086                                 0.000
 0.000  4096                0          NaN         NaN                    NaN               0.021              0.024                                 0.000
 0.020   512                0          NaN         NaN                    NaN               0.075              0.087                                 0.000
 0.020  4096                0          NaN         NaN                    NaN               0.019              0.025                                 0.000
 0.040   512                0          NaN         NaN                    NaN               0.078              0.088                                 0.000
 0.040  4096                0          NaN         NaN                    NaN               0.020              0.024                                 0.000
 0.080   512                0          NaN         NaN                    NaN               0.082              0.086                                 0.000
 0.080  4096                0          NaN         NaN                    NaN               0.021              0.024                                 0.000
 0.160   512                3        0.333       0.333                  0.333               0.121              0.088                                 0.667
 0.160  4096                3        0.000       0.000                  0.000               0.022              0.027                                 0.000
 0.320   512                9        0.222       0.111                  0.111               0.082              0.093                                 0.222
 0.320  4096                9        0.000       0.111                  0.000               0.016              0.027                                 0.000
```

- **MDA (trained SAE, 512 units): no level reaches 80% detection.**
- **MDA (trained SAE, 4096 units): no level reaches 80% detection.**
- Random-decoder SAE (512): never reaches 80%
- Random-decoder SAE (4096): never reaches 80%

### False positives at a = 0 (share of audits flagging each head)

```
 size    kind          head  flag_rate  reliance_pass_rate  top5_share
  512  random calcification      0.000               0.000       0.087
  512  random    lobulation      0.000               0.111       0.088
  512  random        margin      0.000               0.222       0.090
  512  random       planted      0.000               0.000       0.086
  512  random    sphericity      0.000               0.111       0.086
  512  random   spiculation      0.222               0.222       0.088
  512  random      subtlety      0.111               0.111       0.093
  512  random       texture      0.000               0.000       0.090
  512 trained calcification      0.333               0.333       0.154
  512 trained    lobulation      0.111               0.333       0.083
  512 trained        margin      0.000               0.000       0.082
  512 trained       planted      0.000               0.000       0.074
  512 trained    sphericity      0.000               0.222       0.083
  512 trained   spiculation      0.222               0.222       0.095
  512 trained      subtlety      0.000               0.111       0.077
  512 trained       texture      0.111               0.111       0.088
 4096  random calcification      0.111               0.111       0.030
 4096  random    lobulation      0.111               0.111       0.028
 4096  random        margin      0.000               0.000       0.027
 4096  random       planted      0.000               0.000       0.024
 4096  random    sphericity      0.000               0.000       0.026
 4096  random   spiculation      0.111               0.111       0.026
 4096  random      subtlety      0.111               0.222       0.026
 4096  random       texture      0.444               0.444       0.030
 4096 trained calcification      0.111               0.111       0.044
 4096 trained    lobulation      0.000               0.000       0.024
 4096 trained        margin      0.000               0.111       0.029
 4096 trained       planted      0.000               0.000       0.021
 4096 trained    sphericity      0.000               0.000       0.027
 4096 trained   spiculation      0.000               0.111       0.029
 4096 trained      subtlety      0.000               0.111       0.022
 4096 trained       texture      0.000               0.111       0.033
```


### Real concepts (primary runs, cbm_joint): top-5 margin share vs the MDA

```
         head  top5_share_mean   min   max
calcification            0.114 0.042 0.163
   lobulation            0.062 0.024 0.088
       margin            0.067 0.025 0.100
   sphericity            0.072 0.034 0.114
  spiculation            0.077 0.020 0.102
     subtlety            0.056 0.021 0.085
      texture            0.076 0.047 0.091
```

- 512 units: no MDA, so no real-concept null can be called informative at this power.
- 4096 units: no MDA, so no real-concept null can be called informative at this power.

Note: the primary SAEs were chosen per backbone by the FVU rule (512 or 4096 units, l1 1e-3), so this comparison mixes sizes; read it against the MDA of the matching size.

## Deviations

# DEVIATIONS (LIDC plant study; whole study POST HOC / SECONDARY)

- 2026-11-26, before running: these spec details were left open and were fixed in config.LIDC_PLANT before any run (interpretations, not changes):
  - The pattern is added AFTER augmentation, so flips and rotations never change its shape or orientation.
  - Fixed grating parameters: sigma 3 px, wavelength 4 px, clip to [0,1].
  - Deterministic positions are used for feature extraction.
  - Extra-pool clusters get their own random P.
  - SAE l1 is fixed at 1e-3, the value the primary rule chose for every LIDC backbone.
  - The random-decoder SAE trains without dead-unit resampling.
  - The per-unit form of the label-shuffle control: val AUC > p95 of the max shuffled val AUC.
  - "Tracks P" = train-best label planted=1.
  - "Detected" = head P's reliance test passes (both p's) AND >= 1 of its top-5 units tracks P.
  - One audit = CBM seed x SAE seed.
  - Bonferroni m = 13 cells x 3 targets = 39.
  - Phase-2 "audit detects the shortcut" = head-P detection rate >= 0.80.
- 2026-11-26 23:2x: a leftover, hung process from the heads study (lidc.heads V5, no progress since 20:24) still holds about 2.3 GB of GPU memory. It was NOT killed (the "never kill jobs by hand" rule). This study runs beside it, with 2 loader workers for memory headroom.
- 2026-11-26 23:4x: my own smoke-test harness (run from stdin, which Windows DataLoader workers cannot re-spawn) hung and was killed. It wrote only to the scratchpad, never to results/. A file-based smoke test then passed end to end.
- 2026-11-27 04:35: stage report_p1 failed 4 times (1 run + 3 resumes); skipped. Last lines:   File "<PYTHON_ENV>\Lib\site-packages\pandas\compat\_optional.py", line 161, in import_optional_dependency     raise ImportError(msg) from err ImportError: `Import tabulate` failed.  Use pip or conda to install the tabulate package. 
- 2026-11-27 16:17: report_p1 failed 4 times because pandas.to_markdown needs 'tabulate', which is not installed in comic-reid (no installs without approval). Fixed with a plain-text table fallback (formatting only; no analysis change). The hung heads-study V5 process was killed with the user's approval.


## Phase 2: shortcut arm (P = 1 for 80% of malignant, 20% of benign)

### Sanity (primary joint baseline malignancy bal acc 0.865)

Head P val balanced accuracy per CBM seed (0 / 1 / 2); eligible = head P >= 0.90.

```
 level        head_P_bal_acc  eligible  dx_bal_acc  dx_auc  dx_drop_vs_primary  FLAG dx drop > 0.02
 0.040                 0.669         0       0.853   0.915               0.012                False
 0.080                 0.692         0       0.874   0.932              -0.009                False
 0.160 0.933 / 0.963 / 0.963         3       0.894   0.950              -0.030                False
```

### Diagnosis reliance on P (mean over CBM seeds)

```
 level  dx_weight_on_P  dx_bal_acc  removed_dx_bal_acc  phalf_dx_bal_acc  dx_auc  removed_dx_auc  phalf_dx_auc  drop_bal_acc_pattern_removed  drop_bal_acc_P_half  drop_auc_pattern_removed
 0.040           3.013       0.853               0.853             0.829   0.915           0.915         0.912                         0.000                0.023                     0.000
 0.080           2.801       0.874               0.841             0.843   0.932           0.929         0.927                         0.033                0.032                     0.003
 0.160           2.889       0.894               0.844             0.865   0.950           0.906         0.920                         0.051                0.029                     0.044
```

### Detection of head P (detected audits / audits of eligible CBM runs; 1 audit = CBM seed x SAE seed)

```
 level  size  eligible_audits  det_trained  det_random  det_consensus_trained  top5_share_trained  top5_share_random  det_trained_all_runs_incl_ineligible
 0.160   512                6        0.667       0.000                  0.667               0.113              0.101                                 0.667
 0.160  4096                6        0.000       0.000                  0.000               0.023              0.034                                 0.000
```

- **MDA (trained SAE, 512 units): no level reaches 80% detection.**
- **MDA (trained SAE, 4096 units): no level reaches 80% detection.**
- Random-decoder SAE (512): never reaches 80%
- Random-decoder SAE (4096): never reaches 80%

Shortcut detected by the audit (head P detection rate >= 0.80, trained SAE): 512 units: no level; 4096 units: no level
