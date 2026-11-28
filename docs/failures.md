<!-- Redacted copy of results/failures.md: local absolute paths replaced by <PROJECT_ROOT> / <PYTHON_ENV>. Nothing else changed. The original file is kept unmodified on the author's machine. -->

# Why plant phase 2 and the V5 fp32 rerun did not finish (chain job 3a, 2026-11-28)

Both failures were caused by how I launched and cleaned up background processes on 2026-11-27. Neither was memory, NaN or a bug in the analysis code.

## Plant phase 2 (shortcut arm)

**What finished (each run trained once, 30 epochs, no resume, no duplicate epochs in its log):**

| stage | status |
|---|---|
| CBM a=0.04 seed 0 | done (head P 0.669) |
| CBM a=0.08 seed 0 | done (head P 0.692) |
| CBM a=0.16 seeds 0, 1, 2 | done (head P 0.933 / 0.963 / 0.963) |
| CBM a=0.04 seeds 1, 2; a=0.08 seeds 1, 2 | **never started** |
| audit a=0.16 seeds 1, 2 | done |
| audit a=0.04 seeds 0-2; a=0.08 seeds 0-2; a=0.16 seed 0 | **never started** |

**Only one stage failed 4 attempts:** audit a=0.16 seed 2, twice in a row (16:24-16:26 and 16:32-16:34). Its exact error was:

`FileNotFoundError: [Errno 2] No such file or directory: '<PROJECT_ROOT>\checkpoints\lidc\plant\p2_a0.16_seed2.pt'`

**Cause, in plain words:**
- Two copies of `plant_driver2.sh` were running at the same time. The session transcript shows both: bash PID 18720 and bash PID 43456.
- Both read the same "is this stage finished?" files and wrote to the same log. One copy tried to audit the a=0.16 seed 2 CBM while the other copy was still training it, so the checkpoint did not exist yet. That audit was later redone successfully at 16:50.
- At least one copy stopped without writing any error, most likely reaped together with its parent shell. The stages it was responsible for were never started.
- The surviving copy reached the end of its loop and wrote "ALL DONE". The driver did not check that every stage's output existed before saying so.
- Each finished CBM log has exactly one run and its training log has no duplicate epochs. So the finished results were not written by two processes at once and are usable.

## V5 (RadImageNet ResNet-50, fp32 rerun)

**The fp32 rerun never trained a single epoch:**
- Its log (`results/lidc/heads/logs/train_V5_fp32.txt`) is empty. It was created at 16:19:33 and never written again.
- `runs/V5_seed0/` and `checkpoints/lidc/heads/_tmp/V5_seed0/` are empty.

**The "attempt 4" line came from somewhere else.**
- It was written by the OLD heads driver (`heads_driver.sh`, AMP), which was still alive at that point and wrote to the same `driver_log.md`.
- That attempt crashed with `RuntimeError: Parent directory ...\checkpoints\lidc\heads\_tmp\V5_seed0 does not exist`, because I was moving the contaminated V5 folder away while it ran.
- I then killed the old driver trees, with your approval for the hung V5.

**Cause, in plain words:**
- The fp32 driver (bash PID 7976) and its python child stopped within about a minute without any output.
- This is consistent with being killed during that same cleanup, or with the relaunch command that was aborted.
- So V5 fp32 was simply never run. There is no evidence of a memory problem or NaN in fp32.

## Fix (job 3b), no rule changed

The cause was not memory, so no batch or precision change was needed for that reason. These are process-management fixes only:
- **One driver at a time.** The new chain driver takes a lock file (`results/CHAIN.lock`, holding its PID) and refuses to start if another live driver holds it.
- **"ALL DONE" is checked.** The driver only writes "ALL DONE" after it has confirmed that every stage's output file exists. Otherwise it lists what is missing.
- **NaN rule.** A plant CBM that gives NaN is rerun once in fp32, and this is noted.
- **V5 runs alone on the GPU.** Its memory cap is raised to 95%. If the pre-declared batch probe has to go below 32, gradients are accumulated to the same effective batch of 32.
- **New output folders.** New reports go to `results/lidc/plant/phase2_complete/` and `results/lidc/heads/v5_fp32/`. The existing `report.md`, `decision.json` and `DEVIATIONS.md` are not changed.
