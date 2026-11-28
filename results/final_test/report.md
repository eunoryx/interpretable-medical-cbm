# Final test results (the one read of the test split)

**Setup**
- Frozen checkpoints and code: `results/FINAL_TEST_FREEZE.md`. Rules: `config.FINAL_TEST`. Log of the read: `results/final_test/TEST_READ.log`.
- Val = the same code on the val split (`final_test_dryrun_val/`), which reproduces the saved val numbers.
- Mean ± sd over seeds 0-2 (LIDC, Derm7pt) or over the 15 outer folds (BrEaST, where val = each fold's inner val).
- Binary diagnosis: balanced accuracy at p ≥ 0.5, plus AUC. Derm7pt: 5-class balanced accuracy, accuracy, and macro one-vs-rest AUC. Concepts: balanced accuracy.

## LIDC (malignancy, nodule level)

Test nodules: 161 (66 malignant). Concept values outside the val vocabulary: {'subtlety': 0, 'calcification': 0, 'sphericity': 0, 'margin': 0, 'lobulation': 0, 'spiculation': 0, 'texture': 0}.

| model | metric | val | test | test − val |
|---|---|---|---|---|
| joint_lam0.1 | dx bal_acc | 0.865 ± 0.022 | 0.875 ± 0.005 | +0.010 |
| joint_lam0.1 | dx auc | 0.922 ± 0.009 | 0.938 ± 0.010 | +0.016 |
| classifier | dx bal_acc | 0.846 ± 0.019 | 0.838 ± 0.004 | -0.008 |
| classifier | dx auc | 0.907 ± 0.018 | 0.918 ± 0.003 | +0.010 |
| independent | dx bal_acc | 0.780 ± 0.008 | 0.797 ± 0.010 | +0.017 |
| independent | dx auc | 0.866 ± 0.009 | 0.905 ± 0.011 | +0.038 |
| true_concepts_ref | dx bal_acc | 0.821 | 0.849 | +0.028 |
| true_concepts_ref | dx auc | 0.915 | 0.938 | +0.023 |
| seg_b2_mu1 | dx bal_acc | 0.851 ± 0.018 | 0.874 ± 0.025 | +0.022 |
| seg_b2_mu1 | dx auc | 0.926 ± 0.008 | 0.943 ± 0.011 | +0.017 |
| seg_b2_mu1 | dice_centre | 0.808 ± 0.031 | 0.771 ± 0.030 | -0.037 |

Concept heads (LIDC):

| model | metric | val | test | test − val |
|---|---|---|---|---|
| joint_lam0.1 | concept subtlety | 0.565 ± 0.025 | 0.569 ± 0.027 | +0.005 |
| joint_lam0.1 | concept calcification | 0.954 ± 0.033 | 0.881 ± 0.011 | -0.073 |
| joint_lam0.1 | concept sphericity | 0.447 ± 0.018 | 0.501 ± 0.018 | +0.054 |
| joint_lam0.1 | concept margin | 0.544 ± 0.013 | 0.605 ± 0.018 | +0.061 |
| joint_lam0.1 | concept lobulation | 0.567 ± 0.016 | 0.593 ± 0.017 | +0.026 |
| joint_lam0.1 | concept spiculation | 0.618 ± 0.011 | 0.604 ± 0.055 | -0.014 |
| joint_lam0.1 | concept texture | 0.810 ± 0.019 | 0.800 ± 0.015 | -0.010 |
| independent | concept subtlety | 0.545 ± 0.024 | 0.594 ± 0.038 | +0.050 |
| independent | concept calcification | 0.981 ± 0.006 | 0.894 ± 0.018 | -0.087 |
| independent | concept sphericity | 0.448 ± 0.033 | 0.500 ± 0.032 | +0.052 |
| independent | concept margin | 0.559 ± 0.021 | 0.637 ± 0.010 | +0.077 |
| independent | concept lobulation | 0.555 ± 0.016 | 0.609 ± 0.026 | +0.054 |
| independent | concept spiculation | 0.582 ± 0.046 | 0.584 ± 0.048 | +0.001 |
| independent | concept texture | 0.791 ± 0.026 | 0.832 ± 0.028 | +0.041 |
| seg_b2_mu1 | concept subtlety | 0.586 ± 0.013 | 0.603 ± 0.041 | +0.017 |
| seg_b2_mu1 | concept calcification | 0.946 ± 0.005 | 0.881 ± 0.022 | -0.065 |
| seg_b2_mu1 | concept sphericity | 0.454 ± 0.031 | 0.502 ± 0.025 | +0.048 |
| seg_b2_mu1 | concept margin | 0.537 ± 0.027 | 0.598 ± 0.034 | +0.061 |
| seg_b2_mu1 | concept lobulation | 0.546 ± 0.017 | 0.576 ± 0.027 | +0.030 |
| seg_b2_mu1 | concept spiculation | 0.614 ± 0.019 | 0.582 ± 0.032 | -0.032 |
| seg_b2_mu1 | concept texture | 0.824 ± 0.026 | 0.787 ± 0.027 | -0.036 |

Segmentation test masks: 161 of 161 test nodules (cluster-check failures skipped: 0; empty centre slice: 0).

**Plainly:**
- On the 161 test nodules, the joint CBM holds up and is slightly better than on val: balanced accuracy 0.875, AUC 0.938. It stays above the plain classifier (0.838) and above the true-concepts reference in balanced accuracy (0.849), and ties the reference on AUC.
- The concept heads move by up to ±0.09 between val and test in both directions. Calcification is lower on test (-0.07 to -0.09), and sphericity and margin are higher (+0.05 to +0.08). Val (136 nodules) and test are small, so single concepts carry noise of this size.
- The segmentation head reaches a test Dice of 0.771 (val 0.808). Its malignancy result (0.874 / 0.943) is about the same as the joint CBM's.

## Derm7pt (5-class diagnosis)

Test images: 395. Concept values unseen in train: {'pigment_network': 0, 'streaks': 0, 'pigmentation': 3, 'regression_structures': 0, 'dots_and_globules': 0, 'blue_whitish_veil': 0, 'vascular_structures': 0}.

| model | metric | val | test | test − val |
|---|---|---|---|---|
| joint_lam0.1 | dx bal_acc | 0.584 ± 0.041 | 0.566 ± 0.052 | -0.018 |
| joint_lam0.1 | dx acc | 0.645 ± 0.009 | 0.712 ± 0.011 | +0.067 |
| joint_lam0.1 | dx auc | 0.890 ± 0.012 | 0.888 ± 0.006 | -0.003 |
| classifier | dx bal_acc | 0.580 ± 0.052 | 0.585 ± 0.021 | +0.005 |
| classifier | dx acc | 0.627 ± 0.012 | 0.675 ± 0.025 | +0.048 |
| classifier | dx auc | 0.863 ± 0.011 | 0.873 ± 0.004 | +0.010 |
| independent | dx bal_acc | 0.443 ± 0.059 | 0.447 ± 0.021 | +0.005 |
| independent | dx acc | 0.635 ± 0.005 | 0.661 ± 0.013 | +0.025 |
| independent | dx auc | 0.779 ± 0.027 | 0.784 ± 0.013 | +0.005 |
| true_concepts_ref | dx bal_acc | 0.535 | 0.588 | +0.053 |
| true_concepts_ref | dx acc | 0.562 | 0.548 | -0.013 |
| true_concepts_ref | dx auc | 0.820 | 0.850 | +0.031 |

Concept heads (Derm7pt):

| model | metric | val | test | test − val |
|---|---|---|---|---|
| joint_lam0.1 | concept pigment_network | 0.503 ± 0.051 | 0.545 ± 0.031 | +0.042 |
| joint_lam0.1 | concept streaks | 0.636 ± 0.095 | 0.583 ± 0.051 | -0.053 |
| joint_lam0.1 | concept pigmentation | 0.387 ± 0.048 | 0.363 ± 0.040 | -0.024 |
| joint_lam0.1 | concept regression_structures | 0.268 ± 0.007 | 0.343 ± 0.041 | +0.075 |
| joint_lam0.1 | concept dots_and_globules | 0.488 ± 0.008 | 0.558 ± 0.021 | +0.071 |
| joint_lam0.1 | concept blue_whitish_veil | 0.754 ± 0.033 | 0.708 ± 0.033 | -0.046 |
| joint_lam0.1 | concept vascular_structures | 0.207 ± 0.008 | 0.221 ± 0.032 | +0.014 |
| independent | concept pigment_network | 0.579 ± 0.013 | 0.623 ± 0.013 | +0.044 |
| independent | concept streaks | 0.670 ± 0.017 | 0.571 ± 0.009 | -0.099 |
| independent | concept pigmentation | 0.442 ± 0.029 | 0.423 ± 0.027 | -0.019 |
| independent | concept regression_structures | 0.262 ± 0.022 | 0.304 ± 0.011 | +0.042 |
| independent | concept dots_and_globules | 0.562 ± 0.028 | 0.569 ± 0.006 | +0.007 |
| independent | concept blue_whitish_veil | 0.772 ± 0.021 | 0.753 ± 0.045 | -0.018 |
| independent | concept vascular_structures | 0.157 ± 0.010 | 0.166 ± 0.020 | +0.009 |

**Plainly:**
- On the 395 test images, the joint CBM (5-class balanced accuracy 0.566) and the classifier (0.585) are within each other's seed spread, as on val. Macro AUC is 0.888 for the joint CBM and 0.873 for the classifier.
- On val the joint CBM beat the true-concepts reference (0.584 vs 0.535). On test that reverses (0.566 vs 0.588), so the val finding that "the joint CBM beats correct concepts" does not hold on test.
- Concept heads stay above chance and move by up to ±0.10 between splits. 3 test images have a pigmentation value never seen in train and are excluded from that concept and from the reference.

## BrEaST (malignancy, 15 outer test folds)

| model | metric | val | test | test − val |
|---|---|---|---|---|
| joint_lam0.1 | dx bal_acc | 0.763 ± 0.080 | 0.723 ± 0.065 | -0.040 |
| joint_lam0.1 | dx auc | 0.818 ± 0.079 | 0.821 ± 0.065 | +0.002 |
| joint_lam1 | dx bal_acc | 0.757 ± 0.075 | 0.718 ± 0.065 | -0.038 |
| joint_lam1 | dx auc | 0.839 ± 0.055 | 0.827 ± 0.056 | -0.012 |
| joint_lam10 | dx bal_acc | 0.768 ± 0.072 | 0.720 ± 0.059 | -0.048 |
| joint_lam10 | dx auc | 0.832 ± 0.062 | 0.826 ± 0.054 | -0.006 |
| classifier | dx bal_acc | 0.733 ± 0.065 | 0.717 ± 0.047 | -0.016 |
| classifier | dx auc | 0.806 ± 0.077 | 0.816 ± 0.073 | +0.010 |
| independent | dx bal_acc | 0.743 ± 0.071 | 0.717 ± 0.055 | -0.026 |
| independent | dx auc | 0.832 ± 0.066 | 0.812 ± 0.054 | -0.019 |
| true_concepts_ref | dx bal_acc | 0.869 ± 0.050 | 0.850 ± 0.031 | -0.020 |
| true_concepts_ref | dx auc | 0.932 ± 0.038 | 0.904 ± 0.042 | -0.028 |

Concept heads (BrEaST; mean over all 15 folds; folds with ≥ 10 positive and negative test cases per value: shape 15, margin_circumscribed 15, margin_indistinct 15, margin_angular 5, margin_microlobulated 4, margin_spiculated 1, echogenicity 6, posterior_shadowing 10, posterior_enhancement 5, halo 12, calcification 0, skin_thickening 0):

| model | metric | val | test | test − val |
|---|---|---|---|---|
| joint_lam0.1 | concept calcification | 0.532 ± 0.073 | 0.518 ± 0.107 | -0.014 |
| joint_lam0.1 | concept shape | 0.722 ± 0.074 | 0.720 ± 0.081 | -0.002 |
| joint_lam0.1 | concept margin_circumscribed | 0.723 ± 0.070 | 0.747 ± 0.064 | +0.024 |
| joint_lam0.1 | concept margin_indistinct | 0.753 ± 0.070 | 0.716 ± 0.057 | -0.037 |
| joint_lam0.1 | concept margin_angular | 0.672 ± 0.092 | 0.665 ± 0.112 | -0.007 |
| joint_lam0.1 | concept margin_microlobulated | 0.601 ± 0.104 | 0.641 ± 0.110 | +0.040 |
| joint_lam0.1 | concept margin_spiculated | 0.747 ± 0.092 | 0.732 ± 0.086 | -0.015 |
| joint_lam0.1 | concept echogenicity | 0.402 ± 0.079 | 0.474 ± 0.064 | +0.072 |
| joint_lam0.1 | concept posterior_shadowing | 0.804 ± 0.086 | 0.716 ± 0.061 | -0.088 |
| joint_lam0.1 | concept posterior_enhancement | 0.729 ± 0.078 | 0.692 ± 0.107 | -0.037 |
| joint_lam0.1 | concept halo | 0.759 ± 0.073 | 0.753 ± 0.088 | -0.006 |
| joint_lam0.1 | concept skin_thickening | 0.697 ± 0.170 | 0.672 ± 0.194 | -0.025 |
| joint_lam1 | concept calcification | 0.474 ± 0.081 | 0.501 ± 0.057 | +0.027 |
| joint_lam1 | concept shape | 0.744 ± 0.078 | 0.754 ± 0.074 | +0.010 |
| joint_lam1 | concept margin_circumscribed | 0.740 ± 0.053 | 0.771 ± 0.057 | +0.031 |
| joint_lam1 | concept margin_indistinct | 0.767 ± 0.063 | 0.731 ± 0.034 | -0.036 |
| joint_lam1 | concept margin_angular | 0.625 ± 0.100 | 0.626 ± 0.084 | +0.000 |
| joint_lam1 | concept margin_microlobulated | 0.625 ± 0.103 | 0.677 ± 0.107 | +0.052 |
| joint_lam1 | concept margin_spiculated | 0.753 ± 0.139 | 0.746 ± 0.113 | -0.006 |
| joint_lam1 | concept echogenicity | 0.408 ± 0.087 | 0.429 ± 0.044 | +0.021 |
| joint_lam1 | concept posterior_shadowing | 0.774 ± 0.103 | 0.719 ± 0.076 | -0.055 |
| joint_lam1 | concept posterior_enhancement | 0.711 ± 0.092 | 0.697 ± 0.055 | -0.014 |
| joint_lam1 | concept halo | 0.772 ± 0.088 | 0.733 ± 0.073 | -0.039 |
| joint_lam1 | concept skin_thickening | 0.721 ± 0.189 | 0.649 ± 0.180 | -0.073 |
| joint_lam10 | concept calcification | 0.480 ± 0.088 | 0.482 ± 0.058 | +0.002 |
| joint_lam10 | concept shape | 0.739 ± 0.056 | 0.751 ± 0.075 | +0.012 |
| joint_lam10 | concept margin_circumscribed | 0.741 ± 0.064 | 0.783 ± 0.056 | +0.041 |
| joint_lam10 | concept margin_indistinct | 0.754 ± 0.068 | 0.729 ± 0.070 | -0.024 |
| joint_lam10 | concept margin_angular | 0.651 ± 0.122 | 0.631 ± 0.074 | -0.020 |
| joint_lam10 | concept margin_microlobulated | 0.609 ± 0.105 | 0.652 ± 0.124 | +0.043 |
| joint_lam10 | concept margin_spiculated | 0.717 ± 0.120 | 0.753 ± 0.094 | +0.036 |
| joint_lam10 | concept echogenicity | 0.436 ± 0.096 | 0.447 ± 0.074 | +0.012 |
| joint_lam10 | concept posterior_shadowing | 0.793 ± 0.078 | 0.707 ± 0.091 | -0.086 |
| joint_lam10 | concept posterior_enhancement | 0.708 ± 0.095 | 0.711 ± 0.086 | +0.002 |
| joint_lam10 | concept halo | 0.740 ± 0.091 | 0.731 ± 0.080 | -0.009 |
| joint_lam10 | concept skin_thickening | 0.728 ± 0.173 | 0.653 ± 0.189 | -0.075 |
| independent | concept calcification | 0.517 ± 0.073 | 0.497 ± 0.074 | -0.020 |
| independent | concept shape | 0.739 ± 0.073 | 0.752 ± 0.079 | +0.012 |
| independent | concept margin_circumscribed | 0.733 ± 0.065 | 0.774 ± 0.064 | +0.041 |
| independent | concept margin_indistinct | 0.777 ± 0.054 | 0.741 ± 0.049 | -0.035 |
| independent | concept margin_angular | 0.630 ± 0.110 | 0.602 ± 0.090 | -0.028 |
| independent | concept margin_microlobulated | 0.622 ± 0.098 | 0.661 ± 0.093 | +0.039 |
| independent | concept margin_spiculated | 0.770 ± 0.122 | 0.749 ± 0.098 | -0.021 |
| independent | concept echogenicity | 0.413 ± 0.099 | 0.452 ± 0.066 | +0.040 |
| independent | concept posterior_shadowing | 0.781 ± 0.076 | 0.700 ± 0.066 | -0.081 |
| independent | concept posterior_enhancement | 0.727 ± 0.067 | 0.704 ± 0.091 | -0.023 |
| independent | concept halo | 0.763 ± 0.090 | 0.735 ± 0.071 | -0.028 |
| independent | concept skin_thickening | 0.727 ± 0.190 | 0.678 ± 0.184 | -0.049 |

**Plainly:**
- On the outer test folds, every image model scores 0.02-0.05 lower in balanced accuracy than on its inner val, while AUC barely changes (within ±0.02). The joint CBM at fixed λ 0.1 / 1 / 10 (0.718-0.723) ends up no better than the plain classifier (0.717) or the independent CBM (0.717).
- The true-concepts reference stays far ahead (0.850 balanced accuracy, 0.904 AUC). On BrEaST, correct concepts carry much more diagnostic signal than the image models extract.
- Concept heads change by less than ±0.05 between splits for most concepts. The exception is posterior shadowing, which drops 0.06-0.09. Calcification is near chance on both, and the rare concepts are testable in only 0-6 test folds.

