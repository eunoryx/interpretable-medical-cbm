# Interpretable Image Classification and Segmentation

B.Tech project, Shiv Nadar University.
Author: Rishita Mohan (Roll No. 2310110582). Supervisor: Dr. Saurabh Shigwan.

## Overview

This repository contains the code for a study of interpretable medical image classification on three datasets:
dermoscopy (Derm7pt), lung CT nodules (LIDC-IDRI) and breast ultrasound (BrEaST). For each dataset a standard
ResNet-18 classifier is compared with concept bottleneck models (CBMs), which first predict clinical concepts and
then the diagnosis from those concepts. A sparse autoencoder (SAE) audit checks whether the features each concept
head relies on actually track that concept. A planted-signal study measures how often the audit detects a signal
that was deliberately added to the images, and an auxiliary segmentation head tests whether lesion-outline
supervision improves the shape concepts on LIDC.

## Data (not included)

No images, annotations, derived per-case tables or model checkpoints are included in this repository. The datasets
belong to their respective owners and must be obtained from the original sources under their own terms.

| Dataset | Used for | Source |
|---|---|---|
| Derm7pt (7-point criteria evaluation database) | Derm7pt experiments | https://derm.cs.sfu.ca |
| HAM10000 | unlabelled extra images for the Derm7pt SAE only | https://doi.org/10.7910/DVN/DBW86T |
| LIDC-IDRI | LIDC experiments (CT downloaded from TCIA by `lidc/stream_all.py`) | https://www.cancerimagingarchive.net/collection/lidc-idri/ |
| BrEaST (Breast-Lesions-USG) | BrEaST experiments | https://doi.org/10.7937/9wkk-q141 |
| BUS-BRA | unlabelled extra images for the BrEaST SAE only | https://doi.org/10.5281/zenodo.7730709 |
| RadImageNet ResNet-50 weights | one variant (V5) of the LIDC concept-head study | https://github.com/BMEII-AI/RadImageNet |

ImageNet ResNet-18 weights are downloaded by torchvision.

## Setup

Python 3.11 with a CUDA GPU was used (results were produced with PyTorch 2.6.0, CUDA 12.4).

```bash
pip install -r requirements.txt          # install torch/torchvision for your platform from pytorch.org first
cp configs/paths.env.example configs/paths.env    # then edit the data paths
set -a; source configs/paths.env; set +a
```

Data paths are read from the environment variables `DERM7PT_ROOT`, `DATASETS_ROOT` and `HAM10000_DIR`
(defaults: `./data/...`). All other settings, including hyperparameters, seeds and every pre-registered decision
rule, are in `config.py`.

## Running the experiments

Each script in `scripts/` runs one experiment in the order used for the report. Run them from the repository
root with bash. Most steps skip work that has already finished, so a stopped run can be resumed by running the same
script again.

| Experiment | Command | Main output |
|---|---|---|
| Derm7pt classifier and CBMs | `bash scripts/derm7pt_cbm.sh` | `results/derm7pt/summary.md`, `results/cbm/summary_mean_std.csv`, `results/derm7pt/rescore/report.md` |
| Derm7pt SAE audit | `bash scripts/derm7pt_sae_audit.sh` | `results/units/*/summary.csv`, `results/attribution/summary_*.csv`, `results/derm7pt/sae_clf_seeds/report.md` |
| LIDC data preparation | `bash scripts/lidc_data.sh` | `results/lidc/data/datareport.md`, `results/lidc/gates_result.md` |
| LIDC CBMs and SAE audit | `bash scripts/lidc_cbm.sh` | `results/lidc/final_report.md` |
| LIDC concept-head study (V1-V5) | `bash scripts/lidc_heads.sh` | `results/lidc/heads/report.md`, `results/lidc/heads/v5_fp32/report.md` |
| LIDC concept intervention test | `bash scripts/lidc_intervention.sh` | `results/lidc/intervention/report.md` |
| Planted-signal study, phases 1 and 2 | `bash scripts/lidc_planted_signal.sh` | `docs/plant_report.md` (phase 1), `results/lidc/plant/phase2_complete/report.md` |
| Leakage test, audit power, spatial SAE | `bash scripts/lidc_leakage_power_spatial.sh` | `results/lidc/hard_dx/report.md`, `results/lidc/power/report.md`, `results/lidc/spatial_sae/report.md` |
| LIDC segmentation head | `bash scripts/lidc_segmentation.sh` | `results/lidc/shape/REPORT.md`, `results/lidc/seghead/report.md` |
| BrEaST (15 cross-validation folds) | `bash scripts/breast.sh` | `results/breast/summary.md`, `results/breast/shape/REPORT.md` |
| Final test run (already done) | `bash scripts/final_test.sh` | `results/final_test/report.md` |

## Which script produces which result in the report

| Report content | Script | File (under `results/` unless stated) |
|---|---|---|
| Derm7pt validation results: classifier, joint and independent CBM, true-concepts reference | `train_cbm.py`, `jobs/d7_rescore.py` | `derm7pt/summary.md`, `derm7pt/rescore/report.md` |
| Derm7pt SAE audit (units, within-diagnosis check, concept-head attribution) | `train_sae.py`, `analyze_units.py`, `within_dx.py`, `concept_attribution.py`, `attribution_seeds.py`, `jobs/d7_clf_report.py` | `derm7pt/sae_clf_seeds/report.md`, `attribution/summary_*.csv` |
| LIDC data and gates | `lidc/datareport.py`, `lidc/gates.py` | `lidc/data/datareport.md`, `lidc/gates_result.md` |
| LIDC validation results and SAE audit | `lidc/train.py`, `lidc/sae.py`, `lidc/units.py`, `lidc/attribution.py`, `lidc/final_report.py` | `lidc/final_report.md` |
| LIDC concept-head study | `lidc/heads.py` | `lidc/heads/report.md`, `lidc/heads/v5_fp32/report.md` |
| LIDC intervention test | `lidc/intervention.py` | `lidc/intervention/report.md` |
| Planted-signal study | `lidc/plant.py` | phase 1: `docs/plant_report.md` (redacted copy, repository root), `lidc/plant/phase2_complete/report.md` |
| Leakage versus input mismatch | `jobs/hard_dx.py` | `lidc/hard_dx/report.md` |
| Audit power and spatial SAE | `jobs/power.py`, `jobs/spatial_sae.py` | `lidc/power/report.md`, `lidc/spatial_sae/report.md` |
| Segmentation head | `lidc/shape_masks.py`, `lidc/shape_probe.py`, `lidc/shape_seg.py`, `jobs/seg_report.py` | `lidc/shape/REPORT.md`, `lidc/seghead/report.md` |
| BrEaST validation results | `breast/train.py`, `breast/summary.py`, `breast/shape_probe.py` | `breast/summary.md`, `breast/shape/REPORT.md` |
| Final test results (all datasets) | `jobs/final_test.py`, `jobs/final_report.py` | `final_test/report.md`, `FINAL_TEST_FREEZE.md` |
| Summary of the follow-up analyses | (see the rows above) | `CHAIN_SUMMARY.md` |

## Fixed rules

- Train and validation data only for every choice (model selection, thresholds, hyperparameters), until one final
  test run at the end.
- The final test run read the test split exactly once (2026-11-28), with checkpoints and code frozen and
  hash-checked beforehand (`results/FINAL_TEST_FREEZE.md`, `results/TEST_SPLIT_READ.md`).
- Three seeds (0, 1, 2) wherever a model is trained; BrEaST uses 3 repeats of 5-fold cross-validation.
- Thresholds and decision rules were written into `config.py` before the corresponding run.
- Post-hoc analyses are labelled as post hoc in their reports. Deviations from the plan are logged in the
  `DEVIATIONS.md` files under `results/` and in `docs/`.

## Reproducibility notes

- No data and no checkpoints are included, so every number requires downloading the data and retraining.
- The LIDC download and cropping step (`lidc/stream_all.py`) takes many hours and needs substantial temporary
  disk space. DICOM files are deleted after cropping.
- Training used mixed precision (fp16) on a GPU. Retrained models will differ slightly from the reported numbers.
- The final test is one-shot. `jobs/final_test.py` refuses to run on the test split again because
  `results/final_test/TEST_READ.log` exists. A fresh run would also require new checkpoints, and the file hashes
  in the freeze record would no longer match (the data paths in `config.py` were changed for this release).
- `results/` contains only reports and small summary tables. Per-unit tables, image grids, per-case tables and
  logs are kept locally.
- `docs/failures.md`, `docs/plant_DEVIATIONS.md` and `docs/plant_report.md` are copies of three result files with local paths replaced by
  placeholders.

## Limitations

- Several results are negative. Many concept heads are weak.
- The pre-registered leakage rule was not met: most of the drop with true concepts came from input mismatch,
  not from leakage through soft concept probabilities.
- The pooled SAE audit has low power. In the planted-signal study, phase 2 missed its 0.80 detection target
  (0.78 at planted strength a = 0.16).
- The spatial SAE was the only setting that reached the detection target. It has been tested only on the
  planted signal (phase-1 runs), not on the real concepts.
- The segmentation head did not improve any target concept. IoU and a centred-blob baseline Dice were not computed.
- On the Derm7pt test split the joint CBM was below the true-concepts reference in balanced accuracy, which
  reverses the validation result.
- BrEaST is small (256 cases), so its fold-to-fold spread is large.

## Repository layout

```
config.py              all paths, hyperparameters, seeds and pre-registered rules
data.py, models.py, utils.py, backbones.py
train_classifier.py, tune_classifier.py, train_cbm.py           Derm7pt models
extract_features.py, train_sae.py, analyze_units.py, within_dx.py,
concept_attribution.py, attribution_seeds.py                     SAE audit (shared by all datasets)
lidc/                  LIDC-IDRI data, models, SAE audit, heads study, planted signal, segmentation head
breast/                BrEaST data, models, SAE audit, summary
jobs/                  follow-up analyses and the final test run
scripts/               one runner per experiment
configs/               example environment file for data paths
results/               reports and small summary tables
docs/                  redacted copies of two logs that contain local paths
archive/               old drivers and exploratory side work (see archive/README.md)
```

`archive/side_studies/` holds exploratory side work that is not part of the report: a BiomedCLIP backbone,
binary nevus versus melanoma, three concept-head tweaks, and a separate class-weighted CBM comparison.

## License

Code: MIT License (see `LICENSE`). The license covers the code only, not the datasets.
