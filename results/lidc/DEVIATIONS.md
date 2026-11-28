# LIDC unattended run - deviations and judgement calls

Format: what / why / what I chose. Written as they happen (2026-11-23 onward).

1. **BrEaST resumed despite "don't start anything for BrEaST".**
   - What: the message before the unattended run said to pause BrEaST, remove it from the LIDC chain and start nothing for it. The unattended-run message (received after it) says step 4 waits for BrEaST to be *fully finished* (repeat-0 SAE, units, attribution, summary.py), with BrEaST keeping GPU priority.
   - Why: with BrEaST paused, step 4 could never be satisfied and the chain would deadlock; the later message is the operative one.
   - Chosen: BrEaST was paused cleanly first (r0f2 finished all stages; nothing started after it), then resumed for the two remaining folds (r0f3, r0f4) and summary.py; finished stages are skipped, nothing is redone. LIDC GPU work starts after BrEaST writes results/breast/DONE.

2. **SAE pool "excluded nodules" includes the < 3 mm clusters of train patients.**
   - What: the instruction lists excluded nodules as "(malignancy mean = 3, or fewer than 3 readers)"; clusters under 3 mm are also excluded by the inclusion rule.
   - Why: they are equally "nodules excluded by the rules above", unlabelled for this purpose, and from train patients only.
   - Chosen: pool = train crops + 30 views + every non-analysed cluster (mean 3, < 3 readers, or < 3 mm) of TRAIN-split patients. Val/test patients contribute nothing (asserted).

3. **Grouping-rule order of merges.**
   - What: when several values are below 10 at once, the rule does not say which merges first.
   - Chosen: merge the value with the smallest min(train, val) count first (ties -> lower value), then recount; repeat. Fixed in lidc/datareport.py before the report ran.

5. **Memory-guard stop at ~04:20 (RAM ~2.6 of 15.3 GB free; Chrome ~2 GB).**
   - What: Claude Code's memory guard stopped the background shell wrappers of the LIDC stream, the BrEaST finishing job, the LIDC driver and the read-only C: folder-size scan.
   - Effect: the scripts inside the wrappers kept running - BrEaST finished its repeat-0 SAE/units/attribution and went on to summary.py; the LIDC driver detected the stream was gone and resumed it from the resume log (stream restart 1 of 3). Nothing was restarted by hand, nothing was killed by hand.
   - Chosen: no manual restarts. The C: folder-size scan (read-only, not needed for any gate) is NOT restarted, to save memory; the data report will say "measurement not finished".
   - Robustness fix: lidc/datareport.py now de-duplicates crops_meta.csv rows (a kill between writing crop rows and the resume log can repeat rows; lidc/table.py already de-duplicated).

6. **Bug fixed: config.py unimportable after step 5 (~07:28).**
   - What: lidc/fix_cells.py wrote cells_fixed into config.py with json.dumps, so the boolean was written as JSON `false`; `import config` then failed (NameError), and the first training attempt crashed.
   - Chosen: replaced `false` with `False` on that line - a syntax fix only; every fixed value (reference values, 12 cells, m = 36, n_null = 1000) is unchanged and was computed before any model trained. fix_cells.py now writes repr(). The driver's stage retry resumed training (no restart from scratch; nothing had been trained).
   - Fixed values: reference = subtlety 5, calcification 0, sphericity 4, margin 5, lobulation 1, spiculation 1, texture 5; cells = 12; targets = 3; Bonferroni m = 36 (threshold 0.05/36 = 0.00139); n_null = 1,000 (smallest attainable p = 1/1001 = 0.000999 < 0.00139, so the fallback did not fire).
