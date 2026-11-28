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
- 2026-11-27 16:2x: the hung V5 (AMP) process was killed with user approval. Its partial run was archived to runs/_V5_amp_failed/. Decide + report were run for V1-V4 (no success; V5 missing). V5 is rerun ONCE in fp32 (config v5_rerun, written before the rerun), capped at 55% GPU memory / 2 workers because the plant study shares the GPU. Then decide + report are rerun.
