"""Study 2: current joint CBM (lambda 0.1) vs the same CBM with class-weighted concept heads (capped at 10).

    python attribution_compare_cw10.py

Reads the attribution summaries (seed 0: summary_cells.csv, seeds 1-2: *_seeds12.csv, capped: *_cw10.csv),
results/units/*/ and results/attribution/<target>/top_units.csv. Same fixed threshold as everywhere
(alpha / ATTRIBUTION.bonferroni_m, per seed). Val only; test never read. Writes results/attribution/cw10_*.csv.
"""
import pandas as pd

import config as C
from attribution_seeds import mr
from utils import fmt

AT = C.ATTRIBUTION
OUT = C.RESULTS_DIR / "attribution"
VARIANTS = {
    "joint": {"cbm_joint": 0, "cbm_joint_seed1": 1, "cbm_joint_seed2": 2},
    "joint_cw10": {f"cbm_jointcw10_seed{s}": s for s in (0, 1, 2)},
}
UNIT_RUN = {"joint": "cbm_joint_lam0.1_seed{}", "joint_cw10": "cbm_improve_concept_weighted_cap10_joint_lam0.1_seed{}"}
TGT = {t: (v, s) for v, d in VARIANTS.items() for t, s in d.items()}


def load(stem):
    df = pd.concat([pd.read_csv(OUT / f"{stem}{sfx}.csv") for sfx in ("", "_seeds12", "_cw10")])
    df = df[df.target.isin(TGT)].copy()
    df[["variant", "seed"]] = df.target.map(TGT).apply(pd.Series)
    return df


def main():
    thr = AT["alpha"] / AT["bonferroni_m"]
    cells, heads = load("summary_cells"), load("summary_head_accuracy")
    for p in ("p_auc", "p_ablation"):
        cells[f"{p}_ok"] = cells[p] <= thr
    assert (cells.groupby("variant").seed.nunique() == 3).all()

    hacc = heads.groupby(["head", "variant"]).val_bal_acc.agg(mr).unstack()[list(VARIANTS)]
    hacc.to_csv(OUT / "cw10_head_accuracy.csv")

    rows = []
    for (grp, h, v), d0 in cells.groupby(["group", "head", "value"], sort=False):
        row = {"group": grp, "head": h, "value": v}
        for var in VARIANTS:
            d = d0[d0.variant == var]
            row[f"{var}: top5 val AUC"] = mr(d.top_mean_val_auc)
            row[f"{var}: same item /5"] = mr(d.n_top_full_same_item, "{:.1f}")
            row[f"{var}: fire>50% /5"] = mr(d.n_top_fire_gt_half, "{:.1f}")
            row[f"{var}: AUC/abl seeds"] = f"{int(d.p_auc_ok.sum())}/{int(d.p_ablation_ok.sum())}"
            row[f"{var}: both all 3"] = bool((d.p_auc_ok & d.p_ablation_ok).all()) and len(d) == 3
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "cw10_cells.csv", index=False)

    urows = []
    for var, pat in UNIT_RUN.items():
        for s in (0, 1, 2):
            r = C.RESULTS_DIR / "units" / pat.format(s)
            summ = pd.read_csv(r / "summary.csv").set_index("set")
            dx = pd.read_csv(r / "within_dx" / "dx_stratified_summary.csv").set_index("set")
            info = pd.read_json(r / "run_info.json", typ="series")
            urows.append({"variant": var, "seed": s, "sae_l1": info["sae_l1"], "sae_d": info["sae_d_hidden"],
                          "holds_full": summ.loc["full", "n_val_auc>=0.7 (holds up)"],
                          "holds_grouped": summ.loc["grouped", "n_val_auc>=0.7 (holds up)"],
                          "shuf_max_full": summ.loc["full", "ctrl_n_holds_up_max"],
                          "dxshuf_max_full": dx.loc["full", "dxshuf_n_holds_up_max"],
                          "dxshuf_max_grouped": dx.loc["grouped", "dxshuf_n_holds_up_max"]})
    units = pd.DataFrame(urows)
    units.to_csv(OUT / "cw10_units.csv", index=False)

    tops = pd.concat([pd.read_csv(OUT / t / "top_units.csv") for t in TGT])
    tops[["variant", "seed"]] = tops.target.map(TGT).apply(pd.Series)
    hub = (tops[tops.group == "main"].groupby(["variant", "seed", "unit"])
           .agg(n_main_cells=("head", "size"), fire=("fire_frac_train", "first"), best_label=("full_best_label", "first"))
           .reset_index())
    hub = hub[hub.n_main_cells >= 3].sort_values(["variant", "seed", "n_main_cells"], ascending=[True, True, False])
    hub.to_csv(OUT / "cw10_hub_units.csv", index=False)

    pd.set_option("display.width", 300)
    print(f"Bonferroni threshold (unchanged) = {thr:.5f}, per seed. VAL only. mean [min-max] over seeds 0,1,2")
    print("\n##### head val balanced accuracy\n" + hacc.reset_index().to_string(index=False))
    for grp in ("main", "weak"):
        print(f"\n##### {grp.upper()} cells")
        print(table[table.group == grp].drop(columns="group").to_string(index=False))
    print("\n##### cells passing both tests in all 3 seeds")
    for var in VARIANTS:
        x = table[table[f"{var}: both all 3"]]
        print(f"  {var}: " + (", ".join(f"{r.head}={r.value}" for r in x.itertuples()) or "none"))
    print("\n##### unit analysis\n" + units.to_string(index=False))
    print("\n##### hub units (top-5 in >= 3 main cells)\n" + fmt(hub))


if __name__ == "__main__":
    main()
