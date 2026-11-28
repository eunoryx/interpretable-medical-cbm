# LIDC concept-intervention test (POST HOC)

**Setup**
- Models: the saved joint CBMs at the val-chosen λ = 0.1, seeds 0, 1 and 2. Nothing was trained.
- Data: the VAL split only, 136 nodules of which 60 are malignant. The test split was not read.
- Rules are in `config.LIDC_INTERVENTION`, written before the run.
- Code: `lidc/intervention.py`. Per-seed numbers: `per_seed.csv`.

**Metrics.** Malignancy balanced accuracy (at threshold 0.5) and AUC, mean ± sd over the 3 seeds. Condition A reproduces each model's saved val result exactly, which checks the pipeline. Condition D averages 100 random derangements per seed.

| condition | bal. acc. | AUC |
|---|---|---|
| A normal (predicted concept probabilities) | 0.865 ± 0.022 | 0.922 ± 0.009 |
| B full oracle (all 7 concepts = true one-hot) | 0.745 ± 0.012 | 0.843 ± 0.014 |
| C oracle subtlety only | 0.849 ± 0.033 | 0.928 ± 0.010 |
| C oracle calcification only | 0.864 ± 0.021 | 0.921 ± 0.009 |
| C oracle sphericity only | 0.852 ± 0.017 | 0.918 ± 0.011 |
| C oracle margin only | 0.846 ± 0.041 | 0.923 ± 0.011 |
| C oracle lobulation only | 0.862 ± 0.003 | 0.933 ± 0.009 |
| C oracle spiculation only | 0.818 ± 0.003 | 0.914 ± 0.003 |
| C oracle texture only | 0.867 ± 0.024 | 0.922 ± 0.008 |
| D shuffled (another nodule's concept probabilities) | 0.498 ± 0.001 | 0.497 ± 0.002 |
| Reference: true concepts → logistic regression | 0.821 | 0.915 |

## What this means

1. **B is not higher than A.** Giving the diagnosis layer all the correct concepts lowers its balanced accuracy by 0.12 and its AUC by 0.08. No single correct concept helps either: in C, every change is between −0.05 and +0.01 bal. acc. So the diagnosis layer does not gain from correct concepts, and this fits the leakage worry.

2. **The model also beats the reference.** Condition A (0.865) is better than a logistic regression trained directly on the true concepts (0.821). The predicted probabilities therefore carry malignancy information that the consensus concept values do not.

3. **D is far from A.** Shuffling drops the model to chance (0.50), so the diagnosis does depend on the concept vector. It just depends on the soft probabilities the heads output for that nodule, not on the concept values those probabilities are supposed to mean.

4. **Caveat.** One-hot inputs are not the kind of input the layer was trained on: it only ever saw soft probabilities. Part of B's drop may be this mismatch rather than leakage, and this test cannot separate the two.
