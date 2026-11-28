# FINAL TEST FREEZE

Written 2026-11-28 20:44:29, BEFORE any test data was read. Rules: `config.FINAL_TEST`.
Full hashes: `results/final_test/freeze.json`. The test run refuses to start if any checkpoint or code hash differs.

## Rules

- Models = the ones already chosen on val, no retraining / re-selection / re-thresholding.
- LIDC: joint CBM lambda 0.1, ResNet-18 classifier, independent CBM (seeds 0,1,2); true concepts -> logistic regression refit on train exactly as for val (deterministic) and applied to test; segmentation head B2 mu=1 (seeds 0,1,2): malignancy, concept heads and centre-slice Dice exactly as computed on val (pooled over nodules, 56x56, mask > 0.5, prediction sigmoid > 0.5).
- LIDC test masks: built with lidc.shape_masks.crop_mask (same reader-fraction rule and cluster checks as train/val); a nodule failing the cluster check gets no mask and is left out of Dice only (count reported).
- Derm7pt: joint CBM lambda 0.1, classifier (lr1e-4 ep12 strong), independent CBM (seeds 0,1,2); true-concepts LR refit on train as for val. Diagnosis: balanced accuracy and accuracy (argmax), AUC macro one-vs-rest.
- BrEaST: every one of the 15 outer test folds; joint CBM at FIXED lambda 0.1, 1 and 10 (all three reported, no per-fold choice), classifier, independent CBM; true-concepts LR refit on the fold's inner train as for val.
- Binary tasks: balanced accuracy at p >= 0.5 and AUC. Concept heads: balanced accuracy (argmax) for every concept, same grouping maps / value lists as val. A test concept value outside the val vocabulary is excluded from that concept's balanced accuracy (count reported); the true-concepts reference drops such cases (count reported).
- Same preprocessing and AMP autocast as at val time. Mean +- sd over seeds (LIDC, Derm7pt) or the 15 folds (BrEaST).
- Report: val number next to each test number and the difference; 3 plain sentences per dataset. No SAE audit or planted-signal study on test.
- Run once. A rerun only after a crash, with the same checkpoints and the same code (hash-checked).

## Code (sha256, first 16)

- `jobs/final_test.py` 0d1ad9f93800b0cd
- `config.py` 78cbab101f2e54be
- `models.py` 2fbf9334aa5929c5
- `data.py` 216eeeda1d2d7c4e
- `lidc/table.py` 5567266c0160ccfc
- `lidc/train.py` a6ff681d29f05e8f
- `lidc/shape_seg.py` 0cc35b4cea279c32
- `lidc/shape_masks.py` 903fde5de5fc16dc
- `train_cbm.py` fe370177f8adb2db
- `breast/train.py` 98d3e204d0a5a1d7
- `breast/meta.py` ea9dcbe4c429d84a
- `breast/data.py` cbae6446defca6e7

## Checkpoints scored

| dataset | model | seed / fold | path | epoch | config hash | file sha256 (first 16) | status |
|---|---|---|---|---|---|---|---|
| lidc | joint_lam0.1 | 0 | `checkpoints\lidc\joint_lam0.1_seed0.pt` | 26 | e64e6466332be77f | 92f71020813d8173 | ok |
| lidc | classifier | 0 | `checkpoints\lidc\classifier_seed0.pt` | 18 | 64d124db5493ad57 | 6c8e010d2cb22fce | ok |
| lidc | independent | 0 | `checkpoints\lidc\independent_seed0.pt` | 7 | 95e86a3ac3ebe03a | ae30de361df6efcb | ok |
| lidc | seg_b2_mu1 | 0 | `checkpoints\lidc\shape\joint_lam0.1_seg2_mu1_seed0.pt` | 10 | f27c85dfb5c5127f | 31e69ba22ba15b13 | ok |
| derm7pt | joint_lam0.1 | 0 | `checkpoints\cbm\joint_lam0.1_seed0.pt` | 11 | 13c24075a29897ad | ae8fd3be8a5b5af4 | ok |
| derm7pt | classifier | 0 | `checkpoints\classifier_lr0.0001_ep12_strong_seed0.pt` | 11 | 6a432e05c5822c4a | 7490580bec22f37b | ok |
| derm7pt | independent | 0 | `checkpoints\cbm\independent_seed0.pt` | 9 | b64eef3a6a8f0d55 | 28ad34a63835c620 | ok |
| lidc | joint_lam0.1 | 1 | `checkpoints\lidc\joint_lam0.1_seed1.pt` | 26 | 1300d45643c77f44 | f5111dbbd37f8da1 | ok |
| lidc | classifier | 1 | `checkpoints\lidc\classifier_seed1.pt` | 10 | 85a87a38ccc861ce | 3c34ddf1b75a0985 | ok |
| lidc | independent | 1 | `checkpoints\lidc\independent_seed1.pt` | 9 | 90bd971391fc195f | 1c25e5ba0f650702 | ok |
| lidc | seg_b2_mu1 | 1 | `checkpoints\lidc\shape\joint_lam0.1_seg2_mu1_seed1.pt` | 27 | 5759ecb6e9fe9e56 | fb1c625f5208836d | ok |
| derm7pt | joint_lam0.1 | 1 | `checkpoints\cbm\joint_lam0.1_seed1.pt` | 11 | 9b702bc458fc293a | 032ec08f448cc1c9 | ok |
| derm7pt | classifier | 1 | `checkpoints\classifier_lr0.0001_ep12_strong_seed1.pt` | 10 | ef33575f2169fd4e | e4317e4dea3ceb91 | ok |
| derm7pt | independent | 1 | `checkpoints\cbm\independent_seed1.pt` | 11 | 04127c0c4ffda555 | 8893783d04fec8e3 | ok |
| lidc | joint_lam0.1 | 2 | `checkpoints\lidc\joint_lam0.1_seed2.pt` | 12 | 7163095a63f4150d | b196466e06d2aa8d | ok |
| lidc | classifier | 2 | `checkpoints\lidc\classifier_seed2.pt` | 25 | d245a16d85964a87 | f2060109eaa723dc | ok |
| lidc | independent | 2 | `checkpoints\lidc\independent_seed2.pt` | 8 | e0cb81e1f4d2b829 | 8740595bd848b356 | ok |
| lidc | seg_b2_mu1 | 2 | `checkpoints\lidc\shape\joint_lam0.1_seg2_mu1_seed2.pt` | 12 | 0820378c711edaef | 6e8e2a01ea349a2b | ok |
| derm7pt | joint_lam0.1 | 2 | `checkpoints\cbm\joint_lam0.1_seed2.pt` | 10 | 505b966a2d79959b | 324201635a999a14 | ok |
| derm7pt | classifier | 2 | `checkpoints\classifier_lr0.0001_ep12_strong_seed2.pt` | 6 | 73fb2aa0bb620e5b | b298f9333d51cae6 | ok |
| derm7pt | independent | 2 | `checkpoints\cbm\independent_seed2.pt` | 11 | 58fabe1b312510c6 | 8e08d696d1e3ff8d | ok |
| breast | joint_lam0.1 | r0f0 | `checkpoints\breast\r0f0\joint_lam0.1.pt` | 20 | c58e85c37e53a096 | 06b0074ec3cfb94a | ok |
| breast | joint_lam1 | r0f0 | `checkpoints\breast\r0f0\joint_lam1.pt` | 15 | 4e99b598202108e2 | 5ba91f5e26660969 | ok |
| breast | joint_lam10 | r0f0 | `checkpoints\breast\r0f0\joint_lam10.pt` | 26 | 5da9a14a10a457d9 | db8283c273f830aa | ok |
| breast | classifier | r0f0 | `checkpoints\breast\r0f0\classifier.pt` | 17 | cdbd8c501fac0af5 | 1e7abbec14050ce9 | ok |
| breast | independent | r0f0 | `checkpoints\breast\r0f0\independent.pt` | 18 | cc14487da9388923 | 0f3468d435ad98bf | ok |
| breast | joint_lam0.1 | r0f1 | `checkpoints\breast\r0f1\joint_lam0.1.pt` | 13 | 24ed09d97a871716 | 5c119d170e2a4494 | ok |
| breast | joint_lam1 | r0f1 | `checkpoints\breast\r0f1\joint_lam1.pt` | 14 | 4735407c98cd3039 | 60a83061fb7cb3f1 | ok |
| breast | joint_lam10 | r0f1 | `checkpoints\breast\r0f1\joint_lam10.pt` | 18 | 0dae32f05118b3bf | 68a3e7aec1af07d3 | ok |
| breast | classifier | r0f1 | `checkpoints\breast\r0f1\classifier.pt` | 13 | 180926b29125a635 | b4f1083d843421ff | ok |
| breast | independent | r0f1 | `checkpoints\breast\r0f1\independent.pt` | 14 | 54abff024d046992 | 369ab0da93938fa3 | ok |
| breast | joint_lam0.1 | r0f2 | `checkpoints\breast\r0f2\joint_lam0.1.pt` | 16 | 4eaae3758ca890d1 | 1d9fa31b1ec85c37 | ok |
| breast | joint_lam1 | r0f2 | `checkpoints\breast\r0f2\joint_lam1.pt` | 21 | 691788426807392c | c5b4e8a8486ef639 | ok |
| breast | joint_lam10 | r0f2 | `checkpoints\breast\r0f2\joint_lam10.pt` | 29 | cc14e3ee915c215c | 5cd154f7efb31c80 | ok |
| breast | classifier | r0f2 | `checkpoints\breast\r0f2\classifier.pt` | 11 | a6d732e79fb5d400 | 7da36848f37b0e2e | ok |
| breast | independent | r0f2 | `checkpoints\breast\r0f2\independent.pt` | 29 | 9f818e983a973f4e | bd7321cb27b7b2f9 | ok |
| breast | joint_lam0.1 | r0f3 | `checkpoints\breast\r0f3\joint_lam0.1.pt` | 9 | f427443b8044269d | 1aab7f726fd83aa3 | ok |
| breast | joint_lam1 | r0f3 | `checkpoints\breast\r0f3\joint_lam1.pt` | 14 | f7a7baf42a525c4e | 1f387da5e2adede7 | ok |
| breast | joint_lam10 | r0f3 | `checkpoints\breast\r0f3\joint_lam10.pt` | 13 | 17fbd64094874887 | a88cacf27348cf1e | ok |
| breast | classifier | r0f3 | `checkpoints\breast\r0f3\classifier.pt` | 23 | eb14ac34a0e11a67 | 2090951e101ce6a8 | ok |
| breast | independent | r0f3 | `checkpoints\breast\r0f3\independent.pt` | 10 | 377d165ec07bb8db | 05e52b6885e4c2e0 | ok |
| breast | joint_lam0.1 | r0f4 | `checkpoints\breast\r0f4\joint_lam0.1.pt` | 25 | ecc1ae5cefb96b57 | a6b1613c77a6cd64 | ok |
| breast | joint_lam1 | r0f4 | `checkpoints\breast\r0f4\joint_lam1.pt` | 25 | ac1850f3a5cdbc48 | e4d9c3af079fd112 | ok |
| breast | joint_lam10 | r0f4 | `checkpoints\breast\r0f4\joint_lam10.pt` | 16 | 580329284304af9d | fb46669f99d2f301 | ok |
| breast | classifier | r0f4 | `checkpoints\breast\r0f4\classifier.pt` | 22 | f0c9551d2e256f05 | b612de150a22c5d0 | ok |
| breast | independent | r0f4 | `checkpoints\breast\r0f4\independent.pt` | 14 | b439cd8c170a64d6 | bd3cd2553234507f | ok |
| breast | joint_lam0.1 | r1f0 | `checkpoints\breast\r1f0\joint_lam0.1.pt` | 13 | 83c557c1d189d033 | 5babf5ebf1dfb44d | ok |
| breast | joint_lam1 | r1f0 | `checkpoints\breast\r1f0\joint_lam1.pt` | 27 | 48dee853eb4a2be9 | 30b7869a9f519726 | ok |
| breast | joint_lam10 | r1f0 | `checkpoints\breast\r1f0\joint_lam10.pt` | 10 | 8f28873e34d92960 | 013aad3a0376dff5 | ok |
| breast | classifier | r1f0 | `checkpoints\breast\r1f0\classifier.pt` | 6 | 3bd6c5ce5cdd3535 | 63d010e93d39128a | ok |
| breast | independent | r1f0 | `checkpoints\breast\r1f0\independent.pt` | 11 | 5500717f91cff3e9 | db22f67568a8b9e4 | ok |
| breast | joint_lam0.1 | r1f1 | `checkpoints\breast\r1f1\joint_lam0.1.pt` | 13 | 8c3bfa73c6f3d717 | f682776c607f40b2 | ok |
| breast | joint_lam1 | r1f1 | `checkpoints\breast\r1f1\joint_lam1.pt` | 17 | c04722c89365d7b6 | 63565e9434fd1f6a | ok |
| breast | joint_lam10 | r1f1 | `checkpoints\breast\r1f1\joint_lam10.pt` | 22 | d7458a56a295fc58 | df8fd5829e603233 | ok |
| breast | classifier | r1f1 | `checkpoints\breast\r1f1\classifier.pt` | 5 | 12e2e21a647b93fc | 586ff25ad56b0a63 | ok |
| breast | independent | r1f1 | `checkpoints\breast\r1f1\independent.pt` | 22 | 166e9fe14d490996 | e113c2eaf5cd7850 | ok |
| breast | joint_lam0.1 | r1f2 | `checkpoints\breast\r1f2\joint_lam0.1.pt` | 10 | 5e530199dad13311 | a9d70fdc1c7f5e2b | ok |
| breast | joint_lam1 | r1f2 | `checkpoints\breast\r1f2\joint_lam1.pt` | 11 | e5bc79ec11879a38 | 1449696f801a315f | ok |
| breast | joint_lam10 | r1f2 | `checkpoints\breast\r1f2\joint_lam10.pt` | 18 | 35b21d965996d130 | cdffedcc5592d520 | ok |
| breast | classifier | r1f2 | `checkpoints\breast\r1f2\classifier.pt` | 13 | ffc11e92f67708e8 | c27d7a29f47c1992 | ok |
| breast | independent | r1f2 | `checkpoints\breast\r1f2\independent.pt` | 12 | 818da81b2ef233e9 | ac0adb106a643f2c | ok |
| breast | joint_lam0.1 | r1f3 | `checkpoints\breast\r1f3\joint_lam0.1.pt` | 25 | 745de772e87ccd70 | cc217bcaeec57611 | ok |
| breast | joint_lam1 | r1f3 | `checkpoints\breast\r1f3\joint_lam1.pt` | 14 | 92bcdee25d4c7098 | 65416becb9a04922 | ok |
| breast | joint_lam10 | r1f3 | `checkpoints\breast\r1f3\joint_lam10.pt` | 13 | 4b0b6715134dee0f | 41e385501def99a1 | ok |
| breast | classifier | r1f3 | `checkpoints\breast\r1f3\classifier.pt` | 25 | 7d98b406d35298d5 | 8ec3e5ff1613051d | ok |
| breast | independent | r1f3 | `checkpoints\breast\r1f3\independent.pt` | 13 | 9dfe51ccabadfbab | 391c20da17df0e9f | ok |
| breast | joint_lam0.1 | r1f4 | `checkpoints\breast\r1f4\joint_lam0.1.pt` | 21 | 5b42da176a7e37d4 | 30f0687599b6ee87 | ok |
| breast | joint_lam1 | r1f4 | `checkpoints\breast\r1f4\joint_lam1.pt` | 19 | c34161288c709adb | 093b12eb5f5c7b6f | ok |
| breast | joint_lam10 | r1f4 | `checkpoints\breast\r1f4\joint_lam10.pt` | 19 | d14e301ddeb98c39 | ad1f90bce2d2c359 | ok |
| breast | classifier | r1f4 | `checkpoints\breast\r1f4\classifier.pt` | 12 | 4d9db141bf1a632c | 162be1febd117417 | ok |
| breast | independent | r1f4 | `checkpoints\breast\r1f4\independent.pt` | 24 | fae3c484411fde13 | f8c1852eb6f65301 | ok |
| breast | joint_lam0.1 | r2f0 | `checkpoints\breast\r2f0\joint_lam0.1.pt` | 8 | dcf8b864cb917124 | ca0a0e8580ab856e | ok |
| breast | joint_lam1 | r2f0 | `checkpoints\breast\r2f0\joint_lam1.pt` | 28 | 5fb922d41e74708b | 68d1a2812a2d3607 | ok |
| breast | joint_lam10 | r2f0 | `checkpoints\breast\r2f0\joint_lam10.pt` | 13 | 2058d1c35e7ff3b9 | 2da52c2c7f3cc0b1 | ok |
| breast | classifier | r2f0 | `checkpoints\breast\r2f0\classifier.pt` | 13 | c3c23a33b7f28063 | b6bb4cdba57078da | ok |
| breast | independent | r2f0 | `checkpoints\breast\r2f0\independent.pt` | 21 | d9b1032bc20fcb9d | 4eff1894b2851fb7 | ok |
| breast | joint_lam0.1 | r2f1 | `checkpoints\breast\r2f1\joint_lam0.1.pt` | 13 | 62492f2aea57614e | a6297430c957c00e | ok |
| breast | joint_lam1 | r2f1 | `checkpoints\breast\r2f1\joint_lam1.pt` | 15 | 93e5059f83ea882e | 2cfc1651de4b1930 | ok |
| breast | joint_lam10 | r2f1 | `checkpoints\breast\r2f1\joint_lam10.pt` | 14 | 461740b84ff7a928 | 2c9b1e77fe48f2e8 | ok |
| breast | classifier | r2f1 | `checkpoints\breast\r2f1\classifier.pt` | 15 | 90ef9feef5811828 | 9772576ceb877c52 | ok |
| breast | independent | r2f1 | `checkpoints\breast\r2f1\independent.pt` | 24 | 9be4bb6235e58f55 | 746948d977a5cecb | ok |
| breast | joint_lam0.1 | r2f2 | `checkpoints\breast\r2f2\joint_lam0.1.pt` | 23 | c1fe7344201ccdda | aa7179d099edcf99 | ok |
| breast | joint_lam1 | r2f2 | `checkpoints\breast\r2f2\joint_lam1.pt` | 28 | e643d76fb574b369 | f52eb14987e2971b | ok |
| breast | joint_lam10 | r2f2 | `checkpoints\breast\r2f2\joint_lam10.pt` | 26 | 52424c993852b0eb | a7c7372fb2b7a540 | ok |
| breast | classifier | r2f2 | `checkpoints\breast\r2f2\classifier.pt` | 26 | e274b02bb0f9c851 | 4b88c07fddd45419 | ok |
| breast | independent | r2f2 | `checkpoints\breast\r2f2\independent.pt` | 27 | 2a6dcf499a5a9b39 | b60722078ae518db | ok |
| breast | joint_lam0.1 | r2f3 | `checkpoints\breast\r2f3\joint_lam0.1.pt` | 17 | 2a9fec620e265d80 | 7b725f5a6ab5f846 | ok |
| breast | joint_lam1 | r2f3 | `checkpoints\breast\r2f3\joint_lam1.pt` | 26 | 20a5b49920f699a3 | 575c950b0b3081f0 | ok |
| breast | joint_lam10 | r2f3 | `checkpoints\breast\r2f3\joint_lam10.pt` | 24 | a087ee4dcf69489c | 40227fd1149a85a9 | ok |
| breast | classifier | r2f3 | `checkpoints\breast\r2f3\classifier.pt` | 27 | 47ece0c480d25a11 | 8464faed15b792ee | ok |
| breast | independent | r2f3 | `checkpoints\breast\r2f3\independent.pt` | 29 | e7d14bd78b897097 | 907757bd7fe82c23 | ok |
| breast | joint_lam0.1 | r2f4 | `checkpoints\breast\r2f4\joint_lam0.1.pt` | 29 | 46c6c81aeb10523f | 8f2d70fca95b1324 | ok |
| breast | joint_lam1 | r2f4 | `checkpoints\breast\r2f4\joint_lam1.pt` | 25 | 86451b5b71dcf3d2 | b7d13aef9b103d24 | ok |
| breast | joint_lam10 | r2f4 | `checkpoints\breast\r2f4\joint_lam10.pt` | 28 | df03809d57402316 | a4b9488ec92af6f2 | ok |
| breast | classifier | r2f4 | `checkpoints\breast\r2f4\classifier.pt` | 18 | 06cdf5639addc030 | d75791a493642d73 | ok |
| breast | independent | r2f4 | `checkpoints\breast\r2f4\independent.pt` | 24 | 2003b6702fd0d402 | fcc30c651b145b4e | ok |

Plus the deterministic true-concepts -> logistic-regression references (refit with the same code and data as for val: LIDC/Derm7pt on train, BrEaST on each fold's inner train).

## Val dry run (same code, val split) - done before the freeze
- All 113 model/seed/fold rows reproduce the saved val numbers (diagnosis, every concept head, Dice), with max |difference| about 1e-16. There is one exception: Derm7pt independent CBM seed 1, val AUC, differs by 0.0002 from the job-1 re-score, which used batch 64. The final code uses batch 32, like the training-time val evaluation, and fp16 autocast makes the last digits depend on the batch size. Details: `results/final_test_dryrun_val/dryrun_check.json`.
- The test split had not been read at the time of this freeze.
