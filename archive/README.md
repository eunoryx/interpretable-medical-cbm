# Archive

Kept for the record. Not part of the report and not needed to reproduce it.

- `side_studies/`: exploratory side work that is not in the report: BiomedCLIP backbone (`train_biomedclip.py`),
  binary nevus vs melanoma (`nevmel.py`), three concept-head tweaks (`cbm_improve.py`) and the separate
  class-weighted CBM comparison (`attribution_compare_cw10.py`). Class weighting itself (capped at 10) is part of
  the main training code and is not archived.
- `drivers/`: the unattended shell drivers that actually ran the experiments on the author's machine (retries,
  lock files, progress logs). The clean per-experiment commands are in `scripts/`.
- `one_off/fix_cells.py`: wrote the fixed attribution cells into `config.py` once, before any LIDC model trained.

These files were moved here unchanged, except that local interpreter and data paths were replaced by `$PYTHON`
and `$HAM10000_DIR`. They expect to be run from their original folders, so they will not run from here as is.
