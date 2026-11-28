# LIDC concept-head improvement study (POST HOC / SECONDARY; VAL only, test never read)

Pre-registered in `config.LIDC_HEADS` before anything ran. The primary LIDC results are unchanged.
Baseline = main joint CBM, lambda 0.1, 3 seeds. Values are mean ± sd val balanced accuracy over seeds vs the consensus label.
✔ = improves (mean >= baseline + 0.03 AND better in >= 2/3 seeds).
SUCCESS = >= 2 of the 5 weak concepts improved AND malignancy bal acc drop <= 0.02.

## Concept heads

```
       variant      subtlety calcification      sphericity        margin    lobulation   spiculation       texture
      baseline 0.565 ± 0.025 0.954 ± 0.033   0.447 ± 0.018 0.544 ± 0.013 0.567 ± 0.016 0.618 ± 0.011 0.810 ± 0.019
            V1 0.584 ± 0.025 0.979 ± 0.016   0.468 ± 0.005 0.524 ± 0.003 0.541 ± 0.065 0.561 ± 0.026 0.779 ± 0.027
            V2 0.577 ± 0.031 0.982 ± 0.010 0.482 ± 0.017 ✔ 0.521 ± 0.027 0.532 ± 0.019 0.593 ± 0.020 0.776 ± 0.017
            V3 0.565 ± 0.016 0.959 ± 0.025   0.402 ± 0.013 0.545 ± 0.034 0.547 ± 0.022 0.599 ± 0.037 0.803 ± 0.029
            V4 0.581 ± 0.023 0.951 ± 0.015   0.448 ± 0.029 0.477 ± 0.014 0.540 ± 0.007 0.574 ± 0.042 0.709 ± 0.016
            V5       not run       not run         not run       not run       not run       not run       not run
reader ceiling         0.507         0.934           0.473         0.436         0.480         0.507         0.695
```

## Malignancy

```
 variant malignancy_bal_acc malignancy_auc weak_concepts_improved dx_drop_vs_baseline SUCCESS
baseline      0.865 ± 0.022  0.922 ± 0.009                      -                   -       -
      V1      0.847 ± 0.008  0.940 ± 0.015                      0              +0.018      no
      V2      0.843 ± 0.021  0.906 ± 0.014                      1              +0.022      no
      V3      0.857 ± 0.008  0.923 ± 0.013                      0              +0.007      no
      V4      0.846 ± 0.012  0.922 ± 0.014                      0              +0.018      no
```

## Verdict

**Nothing passes the rule.** No variant improves at least 2 of the 5 weak concepts by >= 0.03 (in >= 2/3 seeds) without losing more than 0.02 malignancy balanced accuracy.
Combination run: none (no variant passed).

## Per-concept gains vs baseline (mean over seeds; seeds better)

```
variant     subtlety calcification   sphericity       margin   lobulation  spiculation      texture
     V1 +0.020 (2/3)  +0.025 (3/3) +0.021 (2/3) -0.020 (0/3) -0.026 (1/3) -0.056 (0/3) -0.031 (1/3)
     V2 +0.012 (2/3)  +0.028 (3/3) +0.035 (3/3) -0.023 (0/3) -0.035 (0/3) -0.024 (0/3) -0.034 (0/3)
     V3 +0.000 (2/3)  +0.005 (1/3) -0.044 (0/3) +0.001 (2/3) -0.020 (1/3) -0.019 (1/3) -0.007 (1/3)
     V4 +0.017 (2/3)  -0.003 (1/3) +0.001 (1/3) -0.067 (0/3) -0.027 (0/3) -0.044 (1/3) -0.101 (0/3)
```

## SAE / units / attribution

Not run: no variant was a success (pre-declared: these stages run only for a successful variant).

## Deviations

# DEVIATIONS (LIDC heads study)

- 2026-11-26 19:37: Reader ceiling: LIDC reader identities are not linked across nodules, so 'each radiologist' = each annotation of a nodule; all (reader, nodule) pairs are pooled into one balanced accuracy per concept.

- 2026-11-26 19:37: Reader ceiling / V4: individual rating values absent from the grouping maps were mapped like the nearest mapped value (pre-declared): {'subtlety': [], 'sphericity': [1], 'margin': [], 'lobulation': [], 'spiculation': [], 'texture': []}

- 2026-11-26 (before training): V1/V2 are built from the stored 64 mm / 224 px crops, not by re-cropping the DICOMs (deleted after cropping). The stored crops are 0.286 mm/px, finer than the CT pixels (~0.6-0.8 mm). So the central 32 mm (V1), and the 448 px resize (V2), lose no image information. Only the interpolation chain differs (two bilinear steps instead of one).
- 2026-11-26 (before training): V5 weights come from MONAI/checkpoints `RadImageNet-ResNet50_notop.pth` (a community conversion of the official Keras RadImageNet weights, not the official Google-Drive release). Handling:
  - Keras conv biases are folded exactly into the next BatchNorm's running mean.
  - The stride sits on the first 1x1 conv of each downsampling block (Keras layout).
  - Input uses ImageNet mean/std (baseline recipe). The original RadImageNet preprocessing is not documented with these weights.
- 2026-11-26: the reader ceiling sits BELOW the baseline joint-CBM head on several concepts. This is not an error: one reader vs the consensus of the other 2-3 readers is a noisier comparison than the model vs the consensus of all readers.
- 2026-11-26 20:26: V5 seed 0, attempt 1 crashed at the end of epoch 2: "ValueError: Input contains NaN" in roc_auc_score, meaning the val malignancy probabilities were NaN. That is a numerical divergence of the RadImageNet ResNet-50 under AMP. Attempt 2 resumed from the epoch-1 state.
- About 20:30: Claude Code's low-memory guard killed the driver shell (free RAM about 0.1 GB). The V5 python process survived without its driver. Decide, combination and report were therefore not run by the chain. Nothing was restarted automatically (harness instruction: do not restart after a memory-pressure stop without the user's go-ahead).
- V1-V4 finished (3 seeds each, batch 32 for all, so no batch reduction was needed).

