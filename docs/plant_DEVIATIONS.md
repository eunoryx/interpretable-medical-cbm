<!-- Redacted copy of results/lidc/plant/DEVIATIONS.md: local absolute paths replaced by <PROJECT_ROOT> / <PYTHON_ENV>. Nothing else changed. The original file is kept unmodified on the author's machine. -->

# DEVIATIONS (LIDC plant study; whole study POST HOC / SECONDARY)

- 2026-11-26, before running: these spec details were left open and were fixed in config.LIDC_PLANT before any run (interpretations, not changes):
  - The pattern is added AFTER augmentation, so flips and rotations never change its shape or orientation.
  - Fixed grating parameters: sigma 3 px, wavelength 4 px, clip to [0,1].
  - Deterministic positions are used for feature extraction.
  - Extra-pool clusters get their own random P.
  - SAE l1 is fixed at 1e-3, the value the primary rule chose for every LIDC backbone.
  - The random-decoder SAE trains without dead-unit resampling.
  - The per-unit form of the label-shuffle control: val AUC > p95 of the max shuffled val AUC.
  - "Tracks P" = train-best label planted=1.
  - "Detected" = head P's reliance test passes (both p's) AND >= 1 of its top-5 units tracks P.
  - One audit = CBM seed x SAE seed.
  - Bonferroni m = 13 cells x 3 targets = 39.
  - Phase-2 "audit detects the shortcut" = head-P detection rate >= 0.80.
- 2026-11-26 23:2x: a leftover, hung process from the heads study (lidc.heads V5, no progress since 20:24) still holds about 2.3 GB of GPU memory. It was NOT killed (the "never kill jobs by hand" rule). This study runs beside it, with 2 loader workers for memory headroom.
- 2026-11-26 23:4x: my own smoke-test harness (run from stdin, which Windows DataLoader workers cannot re-spawn) hung and was killed. It wrote only to the scratchpad, never to results/. A file-based smoke test then passed end to end.
- 2026-11-27 04:35: stage report_p1 failed 4 times (1 run + 3 resumes); skipped. Last lines:   File "<PYTHON_ENV>\Lib\site-packages\pandas\compat\_optional.py", line 161, in import_optional_dependency     raise ImportError(msg) from err ImportError: `Import tabulate` failed.  Use pip or conda to install the tabulate package. 
- 2026-11-27 16:17: report_p1 failed 4 times because pandas.to_markdown needs 'tabulate', which is not installed in comic-reid (no installs without approval). Fixed with a plain-text table fallback (formatting only; no analysis change). The hung heads-study V5 process was killed with the user's approval.
- 2026-11-27 16:26: stage audit_p2_a0.16_s2 failed 4 times (1 run + 3 resumes); skipped. Last lines:     super().__init__(open(name, mode))                      ^^^^^^^^^^^^^^^^ FileNotFoundError: [Errno 2] No such file or directory: '<PROJECT_ROOT>\\checkpoints\\lidc\\plant\\p2_a0.16_seed2.pt' 
- 2026-11-27 16:34: stage audit_p2_a0.16_s2 failed 4 times (1 run + 3 resumes); skipped. Last lines:     super().__init__(open(name, mode))                      ^^^^^^^^^^^^^^^^ FileNotFoundError: [Errno 2] No such file or directory: '<PROJECT_ROOT>\\checkpoints\\lidc\\plant\\p2_a0.16_seed2.pt' 
