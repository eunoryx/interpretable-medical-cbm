# Derm7pt VAL re-score of saved checkpoints (POST HOC, chain job 1)

No training. Test split not read. Mean ± sd over seeds 0, 1, 2. AUC = macro one-vs-rest over the 5 classes.

| model | bal. acc. | accuracy | AUC (macro OvR) |
|---|---|---|---|
| joint lam=0.1 | 0.584 ± 0.041 | 0.645 ± 0.009 | 0.891 ± 0.012 |
| joint lam=1 | 0.458 ± 0.050 | 0.624 ± 0.031 | 0.840 ± 0.018 |
| joint lam=10 | 0.416 ± 0.010 | 0.575 ± 0.044 | 0.821 ± 0.010 |
| classifier | 0.580 ± 0.052 | 0.627 ± 0.012 | 0.863 ± 0.011 |
| independent | 0.443 ± 0.059 | 0.635 ± 0.005 | 0.779 ± 0.028 |
| true concepts -> logreg | 0.535 | 0.562 | 0.820 |

Check: max |re-scored bal. acc. - saved bal. acc.| over all 15 checkpoints = 0.0000.
The reference logistic regression (lbfgs) is deterministic, so it is one value, not 3 seeds.
