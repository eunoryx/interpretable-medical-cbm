"""Chain job 2 report: Derm7pt Study 1 classifier SAE audit over seeds 0, 1, 2 (seed 0 = existing runs)."""
import json

import pandas as pd

import config as C

R = C.RESULTS_DIR
OUT = R / "derm7pt" / "sae_clf_seeds"
POOL = "train+aug30+HAM10000"
SEEDS = {0: (R / "sae" / POOL, "ham10000", "study1_probe"),
         1: (R / "sae" / "clf" / "seed1" / POOL, "clf_seed1", "study1_probe_seed1"),
         2: (R / "sae" / "clf" / "seed2" / POOL, "clf_seed2", "study1_probe_seed2")}
THR = C.ATTRIBUTION["alpha"] / C.ATTRIBUTION["bonferroni_m"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cells = [], []
    for s, (sae, units, target) in SEEDS.items():
        ch = json.loads((sae / "chosen.json").read_text())
        u = pd.read_csv(R / "units" / units / "summary.csv").set_index("set")
        c = pd.read_csv(R / "attribution" / target / "cells.csv"); ok = c[c.status == "ok"].copy()
        ok["both"] = (ok.p_auc <= THR) & (ok.p_ablation <= THR); ok["seed"] = s
        cells.append(ok)
        hu = "n_val_auc>=0.7 (holds up)"
        rows.append({"seed": s, "d": ch["d_hidden"], "l1": ch["l1"], "val FVU": round(ch["val_fvu"], 3),
                     "val L0": round(ch["val_l0"], 1),
                     "holds up full (shuffle p95)": f"{u.loc['full', hu]} ({u.loc['full', 'ctrl_n_holds_up_p95']:g})",
                     "holds up grouped (shuffle p95)": f"{u.loc['grouped', hu]} ({u.loc['grouped', 'ctrl_n_holds_up_p95']:g})",
                     "cells tested": len(ok), "pass AUC": int((ok.p_auc <= THR).sum()),
                     "pass ablation": int((ok.p_ablation <= THR).sum()), "pass both": int(ok.both.sum()),
                     "cells passing both": ", ".join(ok[ok.both].label) or "none"})
    t = pd.DataFrame(rows); allc = pd.concat(cells)
    all3 = allc.groupby("label").both.agg(["sum", "count"])
    all3 = sorted(all3[(all3["sum"] == 3) & (all3["count"] == 3)].index)
    hdr = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in t.itertuples(index=False))
    txt = ["# Derm7pt Study 1 classifier: SAE audit over 3 seeds (POST HOC; chain job 2)", "",
           "Seeds 1 and 2 were run exactly like the other Derm7pt backbones: the same SAE pool (train + 30 augmented views + HAM10000),",
           "the same sweep and rule (sparsest val L0 with val FVU <= 0.20), the same unit analysis with a 200-shuffle control,",
           "and the same attribution (post-hoc linear probes, top-5 units, firing-matched nulls).",
           f"The Bonferroni threshold is 0.05/{C.ATTRIBUTION['bonferroni_m']} = {THR:.5f} per test per seed.",
           "Seed 0 rows are the existing runs (`units/ham10000`, `attribution/study1_probe`). Test split not read.", "",
           hdr + body,
           f"Cells passing both tests in all 3 seeds: {', '.join(all3) if all3 else 'none'}.", "",
           "Filled classifier row for `results/derm7pt/summary.md` (seed 0 / 1 / 2): units holding up (full) "
           + " / ".join(r.split(' ')[0] for r in t["holds up full (shuffle p95)"]) + "; cells passing both "
           + " / ".join(str(v) for v in t["pass both"]) + " of " + " / ".join(str(v) for v in t["cells tested"]) + ".", "",
           "Caveat (LIDC planted-signal study): this audit design had low power and a random-decoder SAE matched a trained one,",
           "so passing cells are not evidence that the classifier relies on those concepts."]
    (OUT / "report.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
