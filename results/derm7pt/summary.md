# Derm7pt summary (train/val only; test split not read)

This file is compiled from existing results files only. No new training was run for it. Sources: `results/cbm/runs.csv`, `results/cbm/chosen.json`, `results/classifier/final_seeds.csv`, `results/sae/**/chosen.json`, `results/units/*/summary.csv` and `results/attribution/*/cells.csv`.

## Dataset

**Diagnosis classes** use the standard 5-class grouping from the Kawahara reference code: NEV, MEL, MISC, SK, BCC.

| split | images | NEV | MEL | MISC | SK | BCC |
|---|---|---|---|---|---|---|
| train | 413 | 256 | 90 | 32 | 16 | 19 |
| val | 203 | 100 | 61 | 25 | 10 | 7 |
| test | not read | | | | | |

**Concepts** are the 7-point checklist. The value sets were fixed from TRAIN, which gives 27 values in total.

| concept | values | val bal. acc. chance (1/values) |
|---|---|---|
| pigment_network | 3 (absent, atypical, typical) | 0.333 |
| streaks | 3 (absent, irregular, regular) | 0.333 |
| pigmentation | 4 (absent, diffuse irregular, diffuse regular, localized irregular) | 0.250 |
| regression_structures | 4 (absent, blue areas, combinations, white areas) | 0.250 |
| dots_and_globules | 3 (absent, irregular, regular) | 0.333 |
| blue_whitish_veil | 2 (absent, present) | 0.500 |
| vascular_structures | 8 (absent, arborizing, comma, dotted, hairpin, linear irregular, within regression, wreath) | 0.125 |

**Merging and dropping**
- The primary Derm7pt CBM uses no grouping rule: 0 values are merged and 0 are dropped, and all 27 values are trained.
- The SAE unit analysis skips a label when a split has fewer than 10 positives or negatives:
  - 5 of 27 values are skipped on train: vascular comma, hairpin, linear irregular and wreath, all with 8 or fewer cases.
  - 4 more are skipped on val: pigmentation localized irregular, regression white areas, vascular arborizing and vascular within regression.
- The "grouped" unit-analysis set is one present-vs-absent label per concept (7 labels).
- The attribution family is fixed at 12 cells.
- A separate post-hoc variant, "merged" in `cbm/improve`, collapses pigmentation, regression_structures and vascular_structures to absent/present. It is not the primary model.

## Diagnosis (val)

- **Bal. acc.** is balanced accuracy, the mean of the 5 per-class recalls.
- **Acc.** is plain accuracy.
- No diagnosis AUC was saved for Derm7pt.
- Every entry is the mean ± sd over seeds 0, 1 and 2.

| model | dx bal. acc. | dx acc. | mean concept-head bal. acc. |
|---|---|---|---|
| Joint CBM λ=0.1 (**chosen**) | 0.584 ± 0.041 | 0.645 ± 0.009 | 0.463 ± 0.018 |
| Joint CBM λ=1 | 0.458 ± 0.050 | 0.624 ± 0.031 | 0.491 ± 0.008 |
| Joint CBM λ=10 | 0.416 ± 0.010 | 0.575 ± 0.044 | 0.489 ± 0.009 |
| ResNet-18 classifier (Study 1) | 0.580 ± 0.052 | 0.627 ± 0.012 | – |
| Independent CBM | 0.443 ± 0.059 | 0.635 ± 0.005 | 0.492 ± 0.008 |
| True concepts → logistic regression (reference) | 0.535 (deterministic, one value) | not saved | – |

**How λ was chosen.** λ is the value with the best mean val score over seeds, where score = 0.5 × (dx bal. acc. + mean concept bal. acc.):

| λ | mean val score |
|---|---|
| 0.1 | 0.524 ± 0.012 |
| 1 | 0.474 ± 0.027 |
| 10 | 0.452 ± 0.003 |

**True-concepts reference.** This is a multinomial logistic regression on the one-hot ground-truth train concepts, scored on the one-hot ground-truth val concepts. Its train bal. acc. is 0.648.

**What the comparison shows.**
- The joint CBM matches the plain classifier (0.584 vs 0.580).
- The joint CBM also beats the true-concept reference (0.535) while its concept heads are weaker than the independent CBM's. That means the joint model's diagnosis is not coming only through correct concepts, which is the leakage worry.

## Concept heads (val balanced accuracy, mean [min–max] over 3 seeds)

| concept | chance | joint λ=0.1 | independent | Study 1 linear probe (seed 0, post hoc) |
|---|---|---|---|---|
| blue_whitish_veil | 0.500 | 0.755 [0.722–0.792] | 0.772 [0.748–0.787] | 0.691 |
| streaks | 0.333 | 0.633 [0.527–0.698] | 0.670 [0.653–0.687] | 0.598 |
| pigment_network | 0.333 | 0.503 [0.446–0.545] | 0.579 [0.565–0.591] | 0.529 |
| dots_and_globules | 0.333 | 0.488 [0.481–0.497] | 0.563 [0.530–0.588] | 0.517 |
| pigmentation | 0.250 | 0.387 [0.334–0.424] | 0.442 [0.411–0.468] | 0.384 |
| regression_structures | 0.250 | 0.268 [0.263–0.275] | 0.262 [0.242–0.286] | 0.310 |
| vascular_structures | 0.125 | 0.207 [0.198–0.213] | 0.157 [0.146–0.165] | 0.226 |

- Every head is above chance on average.
- regression_structures is barely above chance in both CBMs.
- vascular_structures is far from usable in both CBMs.
- These three heads (with pigmentation) were labelled "weak, too weak to interpret" in config before attribution.

## SAE audit

**SAE settings.** Each SAE was trained on TRAIN + 30 augmented views per image + unlabelled HAM10000, on the backbone's 512-d features. The settings were chosen by a fixed rule: the sparsest val L0 with val FVU ≤ 0.20, from a sweep over d ∈ {512, 1024, 4096} × L1 ∈ {1e-4 … 3e-2}. Every backbone landed on **d = 512, L1 = 1e-3**.

**How to read the unit columns.**
- "Holds up" means the unit's train-best label has val AUC ≥ 0.70.
- The shuffle control is the 95th percentile over 200 row-shuffles of the label matrix.
- "full" is the 23 one-vs-rest value labels and "grouped" is the 7 present/absent labels.

| model | seed | val FVU | val L0 | holds up, full | shuffle p95, full | holds up, grouped | shuffle p95, grouped |
|---|---|---|---|---|---|---|---|
| Study 1 classifier | 0 | 0.111 | 173.6 | 6 | 1 | 4 | 0 |
| Joint CBM λ=0.1 | 0 | 0.115 | 160.5 | 8 | 1 | 7 | 0 |
| Joint CBM λ=0.1 | 1 | 0.112 | 165.1 | 14 | 1 | 7 | 0 |
| Joint CBM λ=0.1 | 2 | 0.109 | 163.6 | 12 | 1 | 7 | 0 |
| Independent CBM | 0 | 0.107 | 177.8 | 11 | 1 | 8 | 0 |
| Independent CBM | 1 | 0.105 | 181.9 | 11 | 1.05 | 9 | 0 |
| Independent CBM | 2 | 0.108 | 174.3 | 9 | 1 | 6 | 0 |
| Joint CBM, class-weighted heads cap 10 (post hoc) | 0 | 0.115 | 158.8 | 7 | 1 | 3 | 0 |
| Joint CBM, class-weighted heads cap 10 (post hoc) | 1 | 0.114 | 166.2 | 12 | 1 | 9 | 0 |
| Joint CBM, class-weighted heads cap 10 (post hoc) | 2 | 0.112 | 157.3 | 8 | 1 | 7 | 0 |

Every model has more units holding up than its shuffle p95. The shuffle-control 95th percentile of the max val AUC is 0.72–0.74 (full set) and 0.65–0.66 (grouped set).

**Attribution: cells passing both tests.** A cell passes both when the top-5 units' val AUC beats the firing-matched null AND ablating them beats the ablation null. Each test uses the Bonferroni threshold 0.05/36, applied per seed, over 12 cells per model.

| model | seed 0 | seed 1 | seed 2 | passing both in all 3 seeds |
|---|---|---|---|---|
| Joint CBM λ=0.1 | 6 / 12 | 5 / 12 | 2 / 12 | streaks=irregular, pigmentation=diffuse irregular |
| Independent CBM | 3 / 12 | 4 / 12 | 5 / 12 | streaks=regular, blue_whitish_veil=present |
| Joint CBM cw-cap10 (post hoc) | 7 / 12 | 3 / 12 | 2 / 12 | blue_whitish_veil=present |
| Study 1 probe (post hoc readout) | 3 / 12 | – | – | (seed 0 only) |

**Read this with the LIDC planted-signal result in mind.** On LIDC, the same audit design (with the same unit-AUC and Bonferroni approach) did not reliably detect even a near-perfectly learned planted concept. A random-decoder SAE also did as well as a trained one there. So the passes above show that attribution and unit AUC agree beyond the nulls. They are not established evidence that the diagnosis relies on those concepts. The power of this audit on Derm7pt itself has not been measured.

## Missing numbers

| missing | why | run needed? |
|---|---|---|
| Diagnosis AUC (any model) | only balanced accuracy, accuracy and per-class recall were saved | yes, a cheap re-score of the saved checkpoints on val (minutes, no training) |
| True-concepts reference: plain accuracy, AUC | only bal. acc. saved | yes, same cheap re-score |
| Study 1 classifier seeds 1 and 2: SAE, unit analysis, attribution | the SAE pipeline was only run on the seed-0 classifier | yes: 2 SAE sweeps + unit analysis + attribution (the SAE sweep was ~18 configs × ~1 min, so on the order of 30–60 min in total) |
| Planted-signal power check on Derm7pt | never run on this dataset | yes, a new study; would need its own config and approval |

None of these runs were started.
