# LIDC segmentation head (chain job 7): EXISTING B2 runs reported, nothing rebuilt

**What already existed, so nothing was rebuilt.** The earlier post-hoc B2 runs are in `results/lidc/shape/` (`config.LIDC_SHAPE` b2_*).
- Joint CBM ResNet-18, λ=0.1, with an FPN decoder (layer1–3 at 56×56) that predicts the mask from image features only. The mask is never an input.
- Loss = CBM loss + μ·(BCE + soft Dice), μ ∈ {0.1, 1}, 3 seeds, 30 epochs, VAL only.
- Per your spec ("if it already ran, report what exists and skip building"), no new model was trained.

**Masks.**
- 1006 train/val nodules (870 / 136), with 0 empty masks after cropping (`shape/REPORT.md`).
- The existing masks are *reader-fraction* masks (fraction of readers marking each pixel). Dice was computed on the centre slice against fraction > 0.5.
- Your spec asks for pylidc clevel=0.5, which is fraction ≥ 0.5. The two differ only on pixels where exactly half of the readers agree. This was NOT recomputed.

**Choice of μ by your rule** (max mean val Dice): μ=0.1 Dice 0.734 ± 0.030; μ=1 Dice 0.808 ± 0.031 → **μ=1**.
The original B2 had chosen μ=0.1 by val score; it was a different rule, written at the time.

**Not available from the existing runs:**
- IoU (only Dice was saved);
- the trivial centred-blob baseline Dice (never computed);
- whole-volume Dice. Dice is centre-slice only.

## Val results, mean ± sd over 3 seeds (baseline = main joint CBM λ=0.1)

| mu | metric | baseline | seg | gain | seeds_better | helps |
|---|---|---|---|---|---|---|
| 0.1 | subtlety | 0.565 ± 0.025 | 0.573 ± 0.037 | +0.009 | 2 | no |
| 0.1 | calcification | 0.954 ± 0.033 | 0.951 ± 0.005 | -0.003 | 1 | no |
| 0.1 | sphericity | 0.447 ± 0.018 | 0.436 ± 0.035 | -0.010 | 1 | no |
| 0.1 | margin | 0.544 ± 0.013 | 0.549 ± 0.027 | +0.005 | 1 | no |
| 0.1 | lobulation | 0.567 ± 0.016 | 0.539 ± 0.032 | -0.028 | 0 | no |
| 0.1 | spiculation | 0.618 ± 0.011 | 0.634 ± 0.040 | +0.016 | 2 | no |
| 0.1 | texture | 0.810 ± 0.019 | 0.807 ± 0.021 | -0.003 | 2 | no |
| 0.1 | malignancy bal_acc | 0.865 ± 0.022 | 0.866 ± 0.024 | +0.002 | 2 | - |
| 0.1 | malignancy auc | 0.922 ± 0.009 | 0.928 ± 0.010 | +0.006 | 2 | - |
| 1.0 | subtlety | 0.565 ± 0.025 | 0.586 ± 0.013 | +0.021 | 2 | no |
| 1.0 | calcification | 0.954 ± 0.033 | 0.946 ± 0.005 | -0.008 | 1 | no |
| 1.0 | sphericity | 0.447 ± 0.018 | 0.454 ± 0.031 | +0.007 | 2 | no |
| 1.0 | margin | 0.544 ± 0.013 | 0.537 ± 0.027 | -0.007 | 1 | no |
| 1.0 | lobulation | 0.567 ± 0.016 | 0.546 ± 0.017 | -0.021 | 1 | no |
| 1.0 | spiculation | 0.618 ± 0.011 | 0.614 ± 0.019 | -0.004 | 1 | no |
| 1.0 | texture | 0.810 ± 0.019 | 0.824 ± 0.026 | +0.014 | 2 | no |
| 1.0 | malignancy bal_acc | 0.865 ± 0.022 | 0.851 ± 0.018 | -0.013 | 1 | - |
| 1.0 | malignancy auc | 0.922 ± 0.009 | 0.926 ± 0.008 | +0.003 | 2 | - |


## Decision (your rule: helps = gain ≥ 0.03 and better in ≥ 2/3 seeds; succeeds = helps ≥ 2 of the 5 targets and malignancy drop ≤ 0.02)

- μ=0.1: helps none of the 5 targets; malignancy bal. acc. drop -0.002 → **does not succeed**
- μ=1 (chosen): helps none of the 5 targets; malignancy bal. acc. drop +0.013 → **does not succeed**

**Reading.** The decoder learns the masks (Dice 0.73–0.81). Even so, the concept heads, which read the pooled features, do not improve by the margin your rule requires. This matches the earlier conclusion: telling the network *where* the nodule is does not put its *shape* into the pooled features.
