# The test split has been read (once)

- **When:** 2026-11-28, from 20:44:49 to 20:46:27 (`results/final_test/TEST_READ.log`). There was one run, exit code 0, no crash and no rerun.
- **Freeze:** written at 20:44:29, before the read (`results/FINAL_TEST_FREEZE.md`, `results/final_test/freeze.json`).
- **Results:** `results/final_test/report.md`.
- **Guard:** `jobs/final_test.py` refuses to score the test split again, because `TEST_READ.log` exists. A rerun is allowed only with `--crash-rerun`, and only with hash-identical code and checkpoints.
- **Read-only:** these files are set read-only:
  - the Derm7pt test index and the test images;
  - the LIDC test crops and the test masks, which were built in this run;
  - the LIDC split files.
- **Not locked:** each BrEaST outer-test case is a training case in the other folds, so those files cannot be locked. The read is logged here.
- **No further use:** nothing after this point may be chosen, tuned or re-run on the basis of these test numbers.
