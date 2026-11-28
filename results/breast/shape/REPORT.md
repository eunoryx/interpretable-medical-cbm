# BrEaST shape analysis, part A (secondary; pre-registered in config.BREAST_SHAPE on 2026-11-26)

Inner train -> inner val, per fold. Outer test folds were never read.

- **Masks:** all 252 lesion masks have exactly one component.
- **Decision rule:** better than the fold's main joint CBM head in at least 80% of the paired folds (12/15 for A1, 4/5 for A2/A3), and a mean gain of at least 0.02.
- **A1 is an upper bound:** it uses the radiologists' lesion outline.

| head | role | main joint head | A1 mask shape (15 folds) | A2 CBM features (5) | A3 CBM + shape (5) | verdict |
|---|---|---|---|---|---|---|
| shape | primary | 0.750 | **0.829** (14/15) | 0.761 | 0.762 | A1 improves |
| margin_circumscribed | primary | 0.735 | 0.784 (11/15) | 0.781 (4/5) | 0.788 (4/5) | A2/A3 meet the rule; A1 misses by one fold |
| margin_indistinct | primary | 0.779 | 0.754 | 0.790 | 0.776 | no gain |
| margin_spiculated | descriptive | 0.752 | 0.867 (11/15) | 0.668 | 0.676 | large A1 gain, 1 fold short |
| margin_angular | descriptive | 0.668 | 0.742 (11/15) | 0.712 | 0.709 | A1 gain, 1 fold short |
| margin_microlobulated | descriptive | 0.651 | 0.707 (11/15) | 0.599 | 0.593 | A1 gain, 1 fold short |
| calcification | other | 0.481 | 0.608 (12/15) | 0.479 | 0.484 | meets the rule, but probably a proxy (see below) |

- Halo and posterior shadowing/enhancement are worse from shape, as expected: they are not outline properties.
- Calcification "improving" from outline shape is almost certainly a correlate (calcified lesions tend to be irregular or malignant), not a shape signal.
- Malignancy from mask shape only: balanced accuracy 0.775 ± 0.068, AUC 0.843 ± 0.053. The joint CBM gets 0.786 / 0.847.
