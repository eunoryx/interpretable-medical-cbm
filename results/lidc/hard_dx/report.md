# LIDC: does the intervention drop come from leakage or from input mismatch? (POST HOC; chain job 4)

**Setup**
- Joint CBM λ=0.1, seeds 0-2, with the backbone and concept heads frozen.
- A NEW linear diagnosis layer is trained on TRAIN nodules only, with the same recipe as the CBM's diagnosis layer. The last epoch is kept, so nothing is chosen on val.
- Scored on VAL: 136 nodules, 60 of them malignant. The test split was not read.

**Rules** (`config.LIDC_HARD`, written before running):
- **mismatch** if mean H1 bal. acc. >= 0.821 - 0.03 = 0.791;
- **leakage** if soft model - H2 >= 0.03 bal. acc. in at least 2 of 3 seeds.

| model | val bal. acc. | val AUC |
|---|---|---|
| soft model A (predicted probabilities, the CBM's own layer) | 0.865 ± 0.022 | 0.922 ± 0.009 |
| earlier oracle B (true one-hot into the soft-trained layer) | 0.745 ± 0.012 | 0.843 ± 0.014 |
| **H1**: new layer trained and scored on true one-hot | 0.815 ± 0.005 | 0.914 ± 0.000 |
| **H2**: new layer trained and scored on one-hot predicted concepts (argmax) | 0.859 ± 0.012 | 0.919 ± 0.011 |
| true concepts -> logistic regression | 0.821 | 0.915 |

**Per seed (bal. acc.)**

- seed 0: soft 0.882, H1 0.813, H2 0.868 (soft - H2 = +0.015)
- seed 1: soft 0.872, H1 0.821, H2 0.864 (soft - H2 = +0.008)
- seed 2: soft 0.839, H1 0.813, H2 0.846 (soft - H2 = -0.007)

## Under each rule

- **Mismatch rule: MET.** H1 = 0.815. A layer trained on one-hot true concepts does about as well as the logistic-regression reference. So most of condition B's drop (to 0.745) came from feeding one-hot inputs to a layer that had only ever seen soft probabilities.
- **Leakage rule: NOT MET** (0 of 3 seeds with soft - H2 >= 0.03). Reducing the heads' outputs to hard predicted values costs less than 0.03 in every seed, so the soft-probability form of leakage is not shown by this test.
- **Not covered by either rule, observed:** H2 (0.859) is above H1 (0.815) and above the true-concept reference (0.821). The heads' hard predicted values predict malignancy better than the readers' true values do. So the heads lean toward malignancy-predictive values: concept information and malignancy information are mixed in the predicted values themselves, not only in the soft probabilities. This is a different kind of leakage from the one the rule tests, and it is reported as an observation, not as a rule outcome.
- **Caveat:** the frozen heads were trained on the training nodules, so H2's training inputs are cleaner than its val inputs.
