# LIDC shape analysis (secondary; pre-registered in config.LIDC_SHAPE on 2026-11-26; VAL only, test never read)

## Masks
- 1006 train/val nodules (870 / 136). Reader-fraction masks in the crop frame: 0 cluster mismatches, 0 empty.
- Overlays checked visually (`overlay_check/`): the outlines line up with the nodules.

## A: shape features from reader outlines (`A_summary.csv`, `A_per_seed.csv`)
The decision rule is: better than the main joint head in 3/3 seeds, and a mean gain of at least 0.02.

| concept | main joint head | A1 shape only | A3 CNN + shape | verdict |
|---|---|---|---|---|
| sphericity | 0.447 | **0.693** | 0.499 | A1 and A3 improve |
| lobulation | 0.567 | **0.626** | 0.575 | A1 improves |
| margin | 0.544 | 0.497 | 0.574 | no clear gain (A3: 2/3 seeds) |
| spiculation | 0.618 | 0.561 | 0.587 | no gain |

- Malignancy from shape features only: val balanced accuracy 0.884, AUC 0.950. Both are above the joint CBM (0.865 / 0.922).
- A1 is an upper bound: it uses the readers' own outlines, which come from the same readers who gave the labels.

## B: joint CBM + auxiliary segmentation head (`B_summary.csv`)
- **INVALID AS A TEST.** The segmentation head never learned. Val Dice on the centre slice was about 0.01–0.04 at every epoch.
- The pre-registered head is a 1x1 conv on ResNet layer3, which is 14x14. The median nodule covers 0.76% of the crop, about 1.5 cells at 14x14. The head cannot resolve the masks.
- Concept and malignancy numbers are shown in `B_summary.csv` for transparency only. They are ±0.03 noise around the main model; texture is the only 3/3 gain (+0.025).
- B's concept outcomes have been seen. Any redesigned head is a post-hoc deviation and must be labelled as one.

## B2: post-hoc decoder (layer1-3 FPN at 56x56; config.LIDC_SHAPE b2_*; `B2_summary.csv`)
- Sanity gate: **PASS**. Mean val Dice on the centre slice is 0.734 at the chosen mu (0.1); the per-run range is 0.70-0.84. The head now segments the nodules well.
- Concepts: **no concept improves** under the rule (3/3 seeds and gain >= 0.02).
  - sphericity 0.447 -> 0.436
  - lobulation 0.567 -> 0.539 (0/3 seeds)
  - margin 0.544 -> 0.549
  - spiculation 0.618 -> 0.634 (2/3 seeds)
- Malignancy: balanced accuracy 0.866 (vs 0.865), AUC 0.928 (vs 0.922); unchanged within noise.
- Reading: learning *where* the nodule is (mask supervision) does not put its *shape* into the globally pooled features the concept heads use. The gain in A1 comes from explicit shape measurement, not from mask-aware features.
