# BrEaST summary (inner train / inner val only; outer test folds not read)

This file is compiled from existing results only. No new training was run.

Sources:
- `results/breast/runs/r*f*/*/result.json`
- `results/breast/runs/r*f*/true_concept_reference.json` and `chosen_lambda.json`
- `results/breast/data/fold_counts.csv`
- `results/breast/sae/r0f*/*/chosen.json`
- `results/breast/summary/*.csv` (the approved cross-fold summary method)

**"Val" means inner val throughout**, about 41 cases per fold. Inner val is 20% of each outer-training part. The outer test folds have never been read.

## Folds finished

| stage | finished |
|---|---|
| Classifier + CBMs (λ 0.1/1/10) + independent CBM + true-concept reference | **15 of 15** folds (5 folds × repeats 0, 1, 2) |
| SAE, unit analysis, attribution (planned for repeat 0 only, `sae_repeats=[0]`) | **5 of 5** planned folds (r0f0–r0f4) |

Nothing is unfinished, so no further run is needed or scheduled.

## Dataset

- 252 cases: 154 benign and 98 malignant. The 4 "normal" cases are excluded.
- 12 concept heads with 25 values in total.
- The grouping rule is fixed in config: a value with fewer than 25 of the 252 cases is merged a priori into the named neighbour.

Values merged by the grouping rule:
- shape: round (15 cases) went into oval/round.
- echogenicity: anechoic 15, isoechoic 12, complex cystic/solid 11 and hyperechoic 9 became "other".
- posterior "combined" was split into both shadowing and enhancement.
- calcification: the in-mass, intraductal and indefinable values became "yes".
- The multi-select margin became 5 binary heads.

Heads that are kept but not tested:
- skin_thickening has 15 cases, so it is descriptive only (trained, not tested).

Fields left out as concepts because of leakage:
- BIRADS, Interpretation, Diagnosis and Verification.

## Diagnosis (inner val, mean ± sd over the 15 folds)

- **Bal. acc.** is balanced accuracy, the mean of benign and malignant recall.
- **AUC** is the ROC AUC for malignant.

| model | dx bal. acc. | dx AUC | mean concept-head bal. acc. |
|---|---|---|---|
| Joint CBM, λ chosen per fold on inner val | 0.786 ± 0.076 | 0.847 ± 0.066 | 0.687 ± 0.032 |
| Joint CBM λ=0.1 (all folds) | 0.763 ± 0.080 | 0.818 ± 0.079 | 0.678 ± 0.036 |
| Joint CBM λ=1 (all folds) | 0.757 ± 0.075 | 0.839 ± 0.055 | 0.676 ± 0.035 |
| Joint CBM λ=10 (all folds) | 0.768 ± 0.072 | 0.832 ± 0.062 | 0.675 ± 0.030 |
| ResNet-18 classifier | 0.733 ± 0.065 | 0.806 ± 0.077 | – |
| Independent CBM | 0.743 ± 0.071 | 0.832 ± 0.066 | 0.683 ± 0.031 |
| True concepts → logistic regression (reference) | 0.869 ± 0.050 | 0.932 ± 0.038 | – |

**How λ was chosen.** The chosen λ is the one with the best inner-val score in its own fold. Across the 15 folds this was λ=10 six times, λ=0.1 six times and λ=1 three times.

**Optimistic bias.** The "chosen" row is optimistically biased because λ was picked on the same inner val it is scored on. The fixed-λ rows avoid that bias, and they sit at 0.757–0.768.

**What the comparison shows.** The true-concept reference is about 0.08–0.11 bal. acc. above every image model. On BrEaST, then, correct concepts carry more diagnostic signal than the image models extract.

## Concept heads (inner val balanced accuracy)

A head counts as testable in a fold when every non-reference value has at least 10 inner-val cases. The negatives always exceed 10.

| concept | chance | testable folds (of 15) | joint (chosen λ), mean ± sd over testable folds | independent, same folds | joint, all 15 folds (descriptive only) |
|---|---|---|---|---|---|
| shape | 0.500 | 15 | 0.750 ± 0.064 | 0.739 ± 0.073 | 0.750 |
| margin_circumscribed | 0.500 | 15 | 0.735 ± 0.057 | 0.733 ± 0.065 | 0.735 |
| margin_indistinct | 0.500 | 15 | 0.779 ± 0.059 | 0.777 ± 0.054 | 0.779 |
| posterior_shadowing | 0.500 | 6 | 0.812 ± 0.076 | 0.760 ± 0.062 | 0.807 |
| halo | 0.500 | 3 | 0.749 ± 0.111 | 0.748 ± 0.093 | 0.764 |
| calcification | 0.500 | 1 | 0.553 (one fold) | 0.429 (one fold) | 0.481 |
| echogenicity (3 values) | 0.333 | 0 (heterogeneous alone ≥ 10 in 7, other ≥ 10 in 2) | – | – | 0.427 |
| margin_angular | 0.500 | 0 (max 9 positives) | – | – | 0.668 |
| margin_microlobulated | 0.500 | 0 (max 9) | – | – | 0.651 |
| margin_spiculated | 0.500 | 0 (max 9) | – | – | 0.752 |
| posterior_enhancement | 0.500 | 0 (max 9) | – | – | 0.716 |
| skin_thickening (descriptive) | 0.500 | 0 (max 6) | – | – | 0.716 |

- Only 3 concepts (shape, margin_circumscribed and margin_indistinct) are testable in every fold.
- Six are never testable on inner val. Their all-fold numbers rest on 1–9 positives per fold and should not be read as performance.
- Calcification and echogenicity are near chance.

## SAE audit (repeat 0, folds 0–4)

Each fold trains its own SAE, so unit indices are not comparable across folds. Results are pooled per concept cell only. The SAE settings were chosen by a fixed rule: the sparsest inner-val L0 with inner-val FVU ≤ 0.20, over d ∈ {512, 1024, 4096} × L1.

| fold | backbone | d | L1 | inner-val FVU | inner-val L0 |
|---|---|---|---|---|---|
| 0 | classifier | 512 | 3e-4 | 0.081 | 341.8 |
| 0 | joint (λ=10) | 1024 | 1e-3 | 0.191 | 178.9 |
| 0 | independent | 512 | 1e-3 | 0.200 | 143.8 |
| 1 | classifier | 512 | 1e-3 | 0.193 | 161.9 |
| 1 | joint (λ=0.1) | 512 | 1e-3 | 0.198 | 151.9 |
| 1 | independent | 512 | 3e-4 | 0.082 | 333.4 |
| 2 | classifier | 512 | 3e-4 | 0.076 | 348.3 |
| 2 | joint (λ=0.1) | 512 | 1e-3 | 0.194 | 145.7 |
| 2 | independent | 512 | 3e-4 | 0.086 | 323.7 |
| 3 | classifier | 512 | 1e-3 | 0.192 | 163.0 |
| 3 | joint (λ=10) | 512 | 1e-3 | 0.186 | 156.2 |
| 3 | independent | 512 | 3e-4 | 0.077 | 339.0 |
| 4 | classifier | 512 | 3e-4 | 0.078 | 334.1 |
| 4 | joint (λ=0.1) | 512 | 1e-3 | 0.192 | 143.3 |
| 4 | independent | 512 | 1e-3 | 0.193 | 154.1 |

**Units holding up.** A unit holds up when its inner-val AUC is ≥ 0.70 for its inner-train-best label. Each entry below is the units holding up, then the label-shuffle 95th percentile in brackets, then the within-class (benign/malignant) shuffle 95th percentile in brackets.

| fold | classifier, full | classifier, grouped | joint, full | joint, grouped | independent, full | independent, grouped |
|---|---|---|---|---|---|---|
| 0 | 1 (2 / 5) | 4 (3 / 8) | 1 (0 / 2) | 0 (1 / 3) | 2 (1 / 3) | 6 (1 / 6) |
| 1 | 10 (2 / 5) | 12 (4 / 9) | 5 (2 / 5) | 6 (3 / 6) | 9 (5 / 7) | 16 (6 / 12) |
| 2 | 6 (3 / 7) | 5 (5 / 9) | 3 (2 / 4) | 6 (2 / 8) | 10 (4 / 5) | 13 (5 / 9) |
| 3 | 12 (2 / 6) | 16 (3 / 6) | 11 (2 / 5) | 15 (3 / 6) | 19 (5 / 8) | 22 (5 / 9) |
| 4 | 8 (2 / 8) | 10 (4 / 8) | 3 (1 / 4) | 4 (2 / 6) | 4 (1 / 3) | 4 (2 / 4) |

- Most counts beat the plain label shuffle.
- Fewer beat the within-class shuffle, which keeps the benign/malignant split. Many units that hold up track malignancy rather than the concept itself:
  - classifier: 5 of 10 cells beat it (strictly above);
  - joint: 2 of 10 cells beat it;
  - independent: 7 of 10 cells beat it.

**Attribution: cells passing both tests.** A cell passes both when the top-5 units' AUC beats the firing-matched null AND ablating them beats the ablation null. The threshold is 0.05/36 per test, per fold.

| target | testable cells per fold (f0–f4) | cells passing both, per fold |
|---|---|---|
| Joint CBM | 3, 5, 4, 5, 4 | 0, 0, 0, 0, 0 |
| Independent CBM | 3, 5, 4, 5, 4 | 0, 0, 0, 0, 0 |
| Study 1 linear probe (post hoc) | 3, 5, 4, 5, 4 | 0, 0, 1, 0, 0 (shape=irregular, fold 2) |

Over 63 testable cell-fold tests, 1 passed both. That is consistent with chance at this threshold.

The LIDC planted-signal study found this audit design has low power, and a random-decoder SAE did as well as a trained one. So this null is not evidence that the CBMs ignore these concepts.

## Missing numbers

| missing | run needed? |
|---|---|
| SAE / unit / attribution for repeats 1 and 2 | not planned (config `sae_repeats=[0]`); a new run would be a design change |
| Concept-head numbers for the 6 never-testable concepts | cannot be fixed by running more: inner val has too few positives (max 9) |
| Planted-signal power check on BrEaST | never run; would be a new study |

No run was started.
