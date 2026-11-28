"""BrEaST cross-fold summary (inner val only; reads finished per-fold outputs, trains nothing).

    python -m breast.summary

Each fold trains its own SAE, so unit indices are not comparable across folds; nothing is pooled per unit.
Everything is summarised per CONCEPT CELL / label, from per-fold results:

A. Diagnosis and concept heads (15 folds: repeats 0-2 x folds 0-4), per model (classifier, joint CBM at the
   fold's chosen lambda, independent CBM, true-concept reference): inner-val dx balanced accuracy and AUC,
   per-head balanced accuracy -> mean, sd, bootstrap interval over folds. Per head value: "testable in k of 15"
   (>= 10 positives and negatives in inner val).
B. Unit analysis (repeat 0, 5 folds; per backbone and label set). Per label L and fold:
     testable  = L used on inner train AND inner val (>= 10 pos and neg in both);
     best-unit inner-val AUC = inner-val AUC of the unit with the highest INNER-TRAIN AUC for L;
     holds up  = >= 1 unit whose train-best label is L has inner-val AUC >= 0.70 (the Derm7pt definition).
   -> testable k/5, holds up k/5 (of testable folds), mean best-unit AUC with a bootstrap interval over folds.
   Per backbone: total units holding up per fold vs the shuffled-label and within-class-shuffle controls.
C. Attribution cells (12 cells x 3 targets; repeat 0, 5 folds). Per cell and fold: testable, top-5 mean
   inner-val AUC, null p95, pass AUC test (p <= 0.05/36), pass ablation test (p <= 0.05/36), pass both,
   number of top-5 units firing on > 50% of inner train.
   -> testable k/5, passes (both) k/5, pass AUC k/5, pass ablation k/5, mean top-5 AUC over testable folds with
   a bootstrap interval over folds, mean number of >50%-firing top units.
D. Linear-probe baseline (repeat 0): probe vs CBM head inner-val balanced accuracy per head and backbone,
   mean over folds; plus the top-5 SAE AUC from C for the same cell.
Bootstrap interval: 2000 resamples of the per-fold values (folds drawn with replacement), seed 0, 2.5/97.5
percentiles of the mean. With 5 (or 15 non-independent) folds these intervals are descriptive only; they are
NOT tests and nothing is selected with them. No threshold is changed.
Writes results/breast/summary/ (refuses to overwrite).
"""
import json

import numpy as np
import pandas as pd

import config as C
from breast.meta import HEADS
from breast.train import tag

B = C.BREAST
A = C.ANALYSIS
OUT = B["results"] / "summary"
N_BOOT, ALPHA = 2000, 0.05 / B["bonferroni_m"]


def boot(x, seed=0):
    x = np.asarray([v for v in x if pd.notna(v)], dtype=float)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (N_BOOT, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ms(x):
    x = pd.Series(x).dropna()
    lo, hi = boot(x)
    return {"n": len(x), "mean": x.mean(), "sd": x.std(), "boot_lo": lo, "boot_hi": hi}


# ---------------------------------------------------------------- A
def part_a():
    rows = []
    for r in B["repeats"]:
        for f in range(B["n_folds"]):
            d = B["results"] / "runs" / tag(r, f)
            lam = json.loads((d / "chosen_lambda.json").read_text())["lam"]
            for model, run in (("classifier", "classifier"), ("joint", f"joint_lam{lam:g}"), ("independent", "independent")):
                res = json.loads((d / run / "result.json").read_text())
                rows.append({"repeat": r, "fold": f, "model": model, "lam": lam if model == "joint" else None,
                             **{k: v for k, v in res.items() if k.startswith(("dx_", "c_", "concept_bal"))}})
            ref = json.loads((d / "true_concept_reference.json").read_text())
            rows.append({"repeat": r, "fold": f, "model": "true_concepts_ref", "dx_bal_acc": ref["dx_bal_acc"],
                         "dx_auc": ref["dx_auc"]})
    per = pd.DataFrame(rows)
    metrics = ["dx_bal_acc", "dx_auc", "concept_bal_acc_mean"] + [f"c_{h}" for h in HEADS]
    summ = [{"model": m, "metric": k, **ms(g[k])} for m, g in per.groupby("model", sort=False)
            for k in metrics if k in g and g[k].notna().any()]
    counts = pd.read_csv(B["results"] / "data" / "fold_counts.csv")
    iv = counts[counts.part == "inner_val"]
    val_cols = [c for c in counts.columns if "=" in c]
    testable = pd.DataFrame({"label": val_cols,
                             "testable_k_of_15": [int(((iv[c] >= A["min_positives"]) & (iv.n - iv[c] >= A["min_positives"])).sum())
                                                  for c in val_cols]})
    return per, pd.DataFrame(summ), testable


# ---------------------------------------------------------------- B
def part_b():
    rows, tot = [], []
    for f in range(B["n_folds"]):
        lam = json.loads((B["results"] / "runs" / tag(0, f) / "chosen_lambda.json").read_text())["lam"]
        for bk, name in (("classifier", "classifier"), ("joint", f"joint_lam{lam:g}"), ("independent", "independent")):
            d = B["results"] / "units" / tag(0, f) / name
            lab = pd.read_csv(d / "labels_used.csv")
            bu = pd.read_csv(d / "best_unit_per_label.csv")          # written by breast.units (per label)
            for s in ("full", "grouped"):
                u = pd.read_csv(d / f"units_{s}.csv")
                for x in lab[lab.set == s].itertuples():
                    t = bool(x.used_train and x.used_val)
                    b = bu[(bu.set == s) & (bu.label == x.label)]
                    hu = u[(u.best_label == x.label) & (u.val_auc >= A["holds_up_auc"])]
                    rows.append({"fold": f, "backbone": bk, "set": s, "label": x.label, "testable": t,
                                 "best_unit_val_auc": float(b.val_auc.iloc[0]) if t and len(b) else np.nan,
                                 "holds_up": bool(len(hu)) if t else np.nan, "n_units_holding_up": len(hu) if t else np.nan})
            sm = pd.read_csv(d / "summary.csv")
            for x in sm.itertuples():
                tot.append({"fold": f, "backbone": bk, "set": x.set, "n_holds_up": x.n_holds_up,
                            "shuffle_mean": x.ctrl_n_holds_up_mean, "shuffle_p95": x.ctrl_n_holds_up_p95,
                            "within_class_shuffle_mean": x.clsshuf_n_holds_up_mean,
                            "within_class_shuffle_p95": x.clsshuf_n_holds_up_p95})
    per = pd.DataFrame(rows)
    g = per.groupby(["backbone", "set", "label"], sort=False)
    summ = pd.DataFrame([{"backbone": k[0], "set": k[1], "label": k[2], "testable_k_of_5": int(d.testable.sum()),
                          "holds_up_k": int(d.holds_up.fillna(False).astype(bool).sum()),
                          **{f"best_unit_auc_{a}": v for a, v in ms(d.best_unit_val_auc).items() if a != "n"}}
                         for k, d in g])
    return per, summ, pd.DataFrame(tot)


# ---------------------------------------------------------------- C, D
def part_cd():
    cells, probes = [], []
    for f in range(B["n_folds"]):
        d = B["results"] / "attribution" / tag(0, f)
        c = pd.read_csv(d / "cells.csv")
        c["fold"] = f
        cells.append(c)
        p = pd.read_csv(d / "probe_baseline.csv")
        p["fold"] = f
        probes.append(p)
    per = pd.concat(cells)
    per["testable"] = per.status == "ok"
    per["pass_auc"] = np.where(per.testable, per.p_auc <= ALPHA, np.nan)
    per["pass_ablation"] = np.where(per.testable, per.p_ablation <= ALPHA, np.nan)
    per["pass_both"] = np.where(per.testable, (per.p_auc <= ALPHA) & (per.p_ablation <= ALPHA), np.nan)
    summ = []
    for (t, h, v), d in per.groupby(["target", "head", "value"], sort=False):
        ok = d[d.testable]
        summ.append({"target": t, "group": d.group.iloc[0], "head": h, "value": v,
                     "testable_k_of_5": len(ok), "pass_both_k": int(ok.pass_both.sum()),
                     "pass_auc_k": int(ok.pass_auc.sum()), "pass_ablation_k": int(ok.pass_ablation.sum()),
                     **{f"top5_auc_{a}": x for a, x in ms(ok.top_mean_val_auc).items() if a != "n"},
                     "null_p95_mean": ok.null_mean_val_auc_p95.mean(),
                     "mean_top_units_firing_gt_half": ok.n_top_fire_gt_half.mean()})
    pr = pd.concat(probes)
    pr_s = pr.groupby(["backbone", "head"], sort=False)[["probe_val_bal_acc", "cbm_head_val_bal_acc"]].mean().reset_index()
    return per, pd.DataFrame(summ), pr, pr_s


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists (outputs are never overwritten)")
    OUT.mkdir(parents=True)
    a_per, a_sum, a_test = part_a()
    b_per, b_sum, b_tot = part_b()
    c_per, c_sum, d_per, d_sum = part_cd()
    for df, n in [(a_per, "A_per_fold"), (a_sum, "A_summary"), (a_test, "A_testable"), (b_per, "B_units_per_fold"),
                  (b_sum, "B_units_summary"), (b_tot, "B_units_totals_vs_controls"), (c_per, "C_attribution_per_fold"),
                  (c_sum, "C_attribution_summary"), (d_per, "D_probe_per_fold"), (d_sum, "D_probe_summary")]:
        df.to_csv(OUT / f"{n}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        print(a_sum[a_sum.metric.isin(["dx_bal_acc", "dx_auc", "concept_bal_acc_mean"])].to_string(index=False))
        print(a_test.to_string(index=False))
        print(b_tot.groupby(["backbone", "set"]).mean(numeric_only=True).drop(columns="fold").to_string())
        print(b_sum[b_sum.holds_up_k > 0].to_string(index=False))
        print(c_sum.to_string(index=False))
        print(d_sum.to_string(index=False))


if __name__ == "__main__":
    main()
