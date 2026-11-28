# Derm7pt Study 1 classifier: SAE audit over 3 seeds (POST HOC; chain job 2)

Seeds 1 and 2 were run exactly like the other Derm7pt backbones: the same SAE pool (train + 30 augmented views + HAM10000),
the same sweep and rule (sparsest val L0 with val FVU <= 0.20), the same unit analysis with a 200-shuffle control,
and the same attribution (post-hoc linear probes, top-5 units, firing-matched nulls).
The Bonferroni threshold is 0.05/36 = 0.00139 per test per seed.
Seed 0 rows are the existing runs (`units/ham10000`, `attribution/study1_probe`). Test split not read.

| seed | d | l1 | val FVU | val L0 | holds up full (shuffle p95) | holds up grouped (shuffle p95) | cells tested | pass AUC | pass ablation | pass both | cells passing both |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 512 | 0.001 | 0.111 | 173.6 | 6 (1) | 4 (0) | 12 | 3 | 7 | 3 | streaks=irregular, streaks=regular, blue_whitish_veil=present |
| 1 | 512 | 0.001 | 0.113 | 177.5 | 4 (1) | 2 (0) | 12 | 4 | 4 | 3 | pigment_network=atypical, pigmentation=diffuse irregular, dots_and_globules=irregular |
| 2 | 512 | 0.001 | 0.111 | 179.8 | 5 (1) | 3 (0) | 12 | 4 | 4 | 4 | streaks=irregular, streaks=regular, pigmentation=diffuse irregular, blue_whitish_veil=present |

Cells passing both tests in all 3 seeds: none.

Filled classifier row for `results/derm7pt/summary.md` (seed 0 / 1 / 2): units holding up (full) 6 / 4 / 5; cells passing both 3 / 3 / 4 of 12 / 12 / 12.

Caveat (LIDC planted-signal study): this audit design had low power and a random-decoder SAE matched a trained one,
so passing cells are not evidence that the classifier relies on those concepts.
