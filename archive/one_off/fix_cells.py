"""Step 5 (before any model trains): fix the reference value per concept, the attribution cells, the Bonferroni
family size and n_null, and write them into config.LIDC['cells_fixed']. Uses TRAIN concept counts only.

    python -m lidc.fix_cells
"""
import json
from pathlib import Path

import config as C
from lidc.table import analysis

L = C.LIDC


def main():
    lab, kept, vocab = analysis()
    tr = lab[lab.split == "train"]
    ref = {}
    for k in kept:
        if k == "calcification":
            ref[k] = 0
        else:
            c = tr[k + "_g"].value_counts()
            ref[k] = int(sorted(c[c == c.max()].index)[0])
    cells = [f"{k}={v}" for k in kept for v in vocab[k] if v != ref[k]]
    m = len(cells) * L["n_attr_targets"]
    n_null = L["attr_n_null"]
    raised = 1 / (n_null + 1) > 0.05 / m
    if raised:
        n_null = L["attr_n_null_fallback"]
    fixed = {"concepts": kept, "vocab": vocab, "reference": ref, "cells": cells, "n_cells": len(cells),
             "n_targets": L["n_attr_targets"], "bonferroni_m": m,
             "formula": f"m = n_cells ({len(cells)}) x n_targets ({L['n_attr_targets']}) = {m}; threshold 0.05/{m}",
             "n_null": n_null, "n_null_raised": raised}
    p = Path(C.PROJECT_ROOT) / "config.py"
    t = p.read_text()
    assert t.count("    cells_fixed=None,") == 1, "cells_fixed already set - not overwriting"
    t = t.replace("    cells_fixed=None,", "    # fixed by lidc/fix_cells.py before any LIDC model trained:\n    cells_fixed="
                  + repr(fixed) + ",")                  # repr, not JSON: config.py is Python (False, not false)
    p.write_text(t)
    if raised:
        with open(L["results"] / "DEVIATIONS.md", "a") as f:
            f.write(f"\n4. **n_null raised from {L['attr_n_null']} to {n_null}** (pre-declared fallback): with m = {m}, "
                    f"the smallest attainable p with 1,000 sets (1/1001) is above 0.05/{m}, so no cell could pass.\n")
    print(json.dumps(fixed, indent=1))


if __name__ == "__main__":
    main()
