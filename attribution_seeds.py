"""Study 2: combine concept attribution (and the unit analysis) over CBM seeds 0, 1, 2.

    python attribution_seeds.py

Reads results/attribution/summary_cells.csv (seed 0 + Study 1 probes) and summary_cells_seeds12.csv,
plus results/units/cbm_*/. Reports mean and range (min-max) over seeds, and which cells pass the
Bonferroni threshold (alpha / ATTRIBUTION.bonferroni_m, unchanged) in all 3 seeds. Val only; no test.
Writes results/attribution/seeds_*.csv.
"""
import numpy as np
import pandas as pd

import config as C
from utils import fmt

AT = C.ATTRIBUTION
OUT = C.RESULTS_DIR / "attribution"
SEEDS = [0, 1, 2]
TARGET = {"cbm_joint": ("joint", 0), "cbm_independent": ("independent", 0),
          "cbm_joint_seed1": ("joint", 1), "cbm_independent_seed1": ("independent", 1),
          "cbm_joint_seed2": ("joint", 2), "cbm_independent_seed2": ("independent", 2),
          "study1_probe": ("study1_probe", None)}
UNIT_RUN = {"joint": "cbm_joint_lam0.1_seed{}", "independent": "cbm_independent_seed{}"}


def load(stem):
    df = pd.concat([pd.read_csv(OUT / f"{stem}.csv"), pd.read_csv(OUT / f"{stem}_seeds12.csv")])
    df[["variant", "seed"]] = df.target.map(TARGET).apply(pd.Series)
    return df


def mr(x, f="{:.3f}"):
    return f"{f.format(x.mean())} [{f.format(x.min())}-{f.format(x.max())}]"


def main():
    thr = AT["alpha"] / AT["bonferroni_m"]
    cells, heads = load("summary_cells"), load("summary_head_accuracy")
    for p in ("p_auc", "p_ablation"):          # recompute from p-values with the same fixed threshold
        cells[f"{p}_ok"] = cells[p] <= thr
    cbm = cells[cells.variant != "study1_probe"]
    n_seeds = cbm.groupby("variant").seed.nunique()
    assert (n_seeds == 3).all(), f"missing seeds: {n_seeds.to_dict()}"

    # ---------------- per cell, per variant
    rows = []
    for (grp, h, v, var), d in cbm.groupby(["group", "head", "value", "variant"], sort=False):
        rows.append({"group": grp, "head": h, "value": v, "variant": var, "n_seeds": len(d),
                     "top5_val_auc": mr(d.top_mean_val_auc), "best5_val_auc": mr(d.best_train_auc5_mean_val_auc),
                     "same_item_of5": mr(d.n_top_full_same_item, "{:.1f}"),
                     "fire_gt_half_of5": mr(d.n_top_fire_gt_half, "{:.1f}"),
                     "ablation_drop_auc": mr(d.ablation_drop_auc),
                     "auc_pass_seeds": int(d.p_auc_ok.sum()), "abl_pass_seeds": int(d.p_ablation_ok.sum()),
                     "auc_pass_all3": bool(d.p_auc_ok.all()), "abl_pass_all3": bool(d.p_ablation_ok.all()),
                     "both_pass_all3": bool((d.p_auc_ok & d.p_ablation_ok).all()),
                     "top5_val_auc_mean": d.top_mean_val_auc.mean()})
    table = pd.DataFrame(rows)
    s1 = cells[cells.variant == "study1_probe"].set_index(["head", "value"])
    table["study1_probe"] = [f"{s1.loc[(r.head, r.value)].top_mean_val_auc:.3f} "
                             f"({'AUC' if s1.loc[(r.head, r.value)].p_auc_ok else '-'}/"
                             f"{'abl' if s1.loc[(r.head, r.value)].p_ablation_ok else '-'})"
                             for r in table.itertuples()]
    table.to_csv(OUT / "seeds_cells.csv", index=False)

    hacc = heads[heads.variant != "study1_probe"].groupby(["head", "variant"]).val_bal_acc.agg(
        lambda x: mr(x)).unstack()
    hacc["study1_probe"] = heads[heads.variant == "study1_probe"].set_index("head").val_bal_acc.map("{:.3f}".format)
    hacc.to_csv(OUT / "seeds_head_accuracy.csv")

    # ---------------- unit analysis over seeds
    urows = []
    for var, pat in UNIT_RUN.items():
        for s in SEEDS:
            r = C.RESULTS_DIR / "units" / pat.format(s)
            summ = pd.read_csv(r / "summary.csv").set_index("set")
            dx = pd.read_csv(r / "within_dx" / "dx_stratified_summary.csv").set_index("set")
            w = pd.read_csv(r / "within_dx" / "within_dx.csv")
            w = w[(w.status == "ok") & (w.split == "val")]
            urows.append({"variant": var, "seed": s,
                          "holds_full": summ.loc["full", "n_val_auc>=0.7 (holds up)"],
                          "holds_grouped": summ.loc["grouped", "n_val_auc>=0.7 (holds up)"],
                          "shuf_max_full": summ.loc["full", "ctrl_n_holds_up_max"],
                          "dxshuf_max_full": dx.loc["full", "dxshuf_n_holds_up_max"],
                          "dxshuf_max_grouped": dx.loc["grouped", "dxshuf_n_holds_up_max"],
                          "within_dx_val_ci_above_half": f"{int((w.ci_lo > 0.5).sum())}/{len(w)}"})
    units = pd.DataFrame(urows)
    units.to_csv(OUT / "seeds_units.csv", index=False)

    # ---------------- hub units (fire on > half of train, in top-5 of >= 3 main cells)
    tops = pd.concat([pd.read_csv(OUT / t / "top_units.csv") for t in TARGET])
    tops[["variant", "seed"]] = tops.target.map(TARGET).apply(pd.Series)
    hub = (tops[tops.group == "main"].groupby(["variant", "seed", "unit"])
           .agg(n_main_cells=("head", "size"), fire=("fire_frac_train", "first"), best_label=("full_best_label", "first"))
           .reset_index())
    hub = hub[(hub.n_main_cells >= 3)].sort_values(["variant", "seed", "n_main_cells"], ascending=[True, True, False])
    hub.to_csv(OUT / "seeds_hub_units.csv", index=False)

    # ---------------- print
    print(f"Bonferroni threshold (unchanged) = {AT['alpha']}/{AT['bonferroni_m']} = {thr:.5f}, applied per seed")
    print("\n##### head val balanced accuracy: mean [min-max] over seeds 0,1,2 (study1_probe = post-hoc readout)")
    print(hacc.reset_index().to_string(index=False))
    show = ["head", "value", "variant", "top5_val_auc", "best5_val_auc", "same_item_of5", "fire_gt_half_of5",
            "ablation_drop_auc", "auc_pass_seeds", "abl_pass_seeds", "both_pass_all3", "study1_probe"]
    for grp in ("main", "weak"):
        print(f"\n##### {grp.upper()} heads" + (" (too weak to interpret)" if grp == "weak" else ""))
        print(table[table.group == grp][show].to_string(index=False))
    print("\n##### cells passing in all 3 seeds (main heads)")
    m = table[table.group == "main"]
    for col, name in (("auc_pass_all3", "AUC test"), ("abl_pass_all3", "ablation test"), ("both_pass_all3", "both")):
        x = m[m[col]]
        print(f"  {name}: " + (", ".join(f"{r.variant} {r.head}={r.value}" for r in x.itertuples()) or "none"))
    print("\n##### unit analysis per seed")
    print(units.to_string(index=False))
    print("\n##### hub units (in top-5 of >= 3 main cells)")
    print(fmt(hub))


if __name__ == "__main__":
    main()
