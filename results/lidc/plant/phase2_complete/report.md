# LIDC planted-signal audit, phase 2 completed (POST HOC; chain 2026-11-28)

Same config.LIDC_PLANT and rules as phase 1 (results/lidc/plant/report.md). Train/val only; test never read.

## Phase 2: shortcut arm (P = 1 for 80% of malignant, 20% of benign)

### Sanity (primary joint baseline malignancy bal acc 0.865)

Head P val balanced accuracy per CBM seed (0 / 1 / 2); eligible = head P >= 0.90.

```
 level        head_P_bal_acc  eligible  dx_bal_acc  dx_auc  dx_drop_vs_primary  FLAG dx drop > 0.02
 0.040 0.669 / 0.653 / 0.684         0       0.851   0.925               0.014                False
 0.080 0.692 / 0.676 / 0.670         0       0.860   0.927               0.005                False
 0.160 0.933 / 0.963 / 0.963         3       0.894   0.950              -0.030                False
```

### Diagnosis reliance on P (mean over CBM seeds)

```
 level  dx_weight_on_P  dx_bal_acc  removed_dx_bal_acc  phalf_dx_bal_acc  dx_auc  removed_dx_auc  phalf_dx_auc  drop_bal_acc_pattern_removed  drop_bal_acc_P_half  drop_auc_pattern_removed
 0.040           2.021       0.851               0.848             0.850   0.925           0.925         0.923                         0.003                0.001                     0.000
 0.080           2.254       0.860               0.846             0.846   0.927           0.925         0.923                         0.014                0.014                     0.002
 0.160           2.889       0.894               0.844             0.865   0.950           0.906         0.920                         0.051                0.029                     0.044
```

### Detection of head P (detected audits / audits of eligible CBM runs; 1 audit = CBM seed x SAE seed)

```
 level  size  eligible_audits  det_trained  det_random  det_consensus_trained  top5_share_trained  top5_share_random  det_trained_all_runs_incl_ineligible
 0.040   512                0          NaN         NaN                    NaN               0.090              0.092                                 0.000
 0.040  4096                0          NaN         NaN                    NaN               0.027              0.028                                 0.000
 0.080   512                0          NaN         NaN                    NaN               0.086              0.095                                 0.000
 0.080  4096                0          NaN         NaN                    NaN               0.033              0.030                                 0.000
 0.160   512                9        0.778       0.000                  0.778               0.110              0.099                                 0.778
 0.160  4096                9        0.000       0.000                  0.000               0.023              0.033                                 0.000
```

- **MDA (trained SAE, 512 units): no level reaches 80% detection.**
- **MDA (trained SAE, 4096 units): no level reaches 80% detection.**
- Random-decoder SAE (512): never reaches 80%
- Random-decoder SAE (4096): never reaches 80%

Shortcut detected by the audit (head P detection rate >= 0.80, trained SAE): 512 units: no level; 4096 units: no level

## Deviations (chain 2026-11-28)

none