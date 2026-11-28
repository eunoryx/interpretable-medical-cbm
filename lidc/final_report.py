"""LIDC final report (VAL only) -> results/lidc/final_report.md, and a short summary printed to stdout.

    python -m lidc.final_report
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from lidc.table import analysis

L = C.LIDC
R = L["results"]
FX = L["cells_fixed"]


def ms(x):
    x = pd.Series(x, dtype=float)
    return f"{x.mean():.3f} ± {x.std():.3f}"


def md(df):
    try:
        return df.to_markdown(index=False, floatfmt=".3f")
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def main():
    out = []
    lab, kept, vocab = analysis()
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    lam = json.loads((R / "runs" / "chosen_lambda.json").read_text())
    runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted((R / "runs").glob("*/result.json"))])
    runs["model"] = np.where(runs["mode"] == "joint", "joint CBM lambda=" + runs["lam"].map(lambda v: f"{v:g}"),
                             np.where(runs["mode"] == "clf", "ResNet-18 classifier", "independent CBM"))
    rows = [{"model": m, "val_bal_acc": ms(g.dx_bal_acc), "val_auc": ms(g.dx_auc), "n_seeds": len(g)}
            for m, g in runs.groupby("model")]
    # malignancy probes: logistic regression on each seed's frozen 512-d features (train -> val)
    for kind, pref in (("probe on classifier features", "classifier_seed"), ("probe on joint CBM features", f"joint_lam{lam['lam']:g}_seed")):
        ba, au = [], []
        for s in L["seeds"]:
            d = L["feats"] / f"{pref}{s}"
            a, b = np.load(d / "train.npz"), np.load(d / "val.npz")
            lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(a["feats"], tr.label)
            p = lr.predict_proba(b["feats"])[:, 1]
            ba.append(balanced_accuracy_score(va.label, p >= 0.5)); au.append(roc_auc_score(va.label, p))
        rows.append({"model": kind, "val_bal_acc": ms(ba), "val_auc": ms(au), "n_seeds": 3})
    ref = json.loads((R / "runs" / "true_concept_reference.json").read_text())
    rows.append({"model": "TRUE concepts -> logistic regression (reference)", "val_bal_acc": f"{ref['dx_bal_acc']:.3f}",
                 "val_auc": f"{ref['dx_auc']:.3f}", "n_seeds": "-"})
    out += ["# LIDC-IDRI final report (VAL only; test split never read)", "",
            f"Labelled nodules: train {len(tr)} ({int(tr.label.sum())} malignant), val {len(va)} ({int(va.label.sum())} malignant). "
            f"Concepts after grouping: {kept}. Joint lambda chosen: {lam['lam']:g} (max mean val score over seeds).", "",
            "## Malignancy (val, mean ± sd over 3 seeds)", "", md(pd.DataFrame(rows)), ""]

    ag = pd.read_csv(R / "data" / "agreement_trainval.csv").set_index("concept")
    j = runs[(runs["mode"] == "joint") & (runs["lam"] == lam["lam"])]
    ind = runs[runs["mode"] == "independent"]
    pb = pd.concat([pd.read_csv(R / "attribution" / f"seed{s}" / "probe_baseline.csv") for s in L["seeds"]
                    if (R / "attribution" / f"seed{s}" / "probe_baseline.csv").exists()])
    crow = []
    for k in kept:
        K = len(vocab[k]); jj = j[f"c_{k}"]
        rel = (jj.mean() - 2 * jj.std() / np.sqrt(len(jj))) > 1 / K
        crow.append({"concept": k, "values": str(vocab[k]), "chance": 1 / K, "joint_head_bal_acc": ms(jj),
                     "indep_head_bal_acc": ms(ind[f"c_{k}"]),
                     "probe_on_classifier": ms(pb[pb.backbone.str.startswith("classifier") & (pb["head"] == k)].probe_val_bal_acc),
                     "reader_pairwise_agreement": ag.loc[k, "mean_pairwise_exact"], "reader_kripp_alpha": ag.loc[k, "kripp_alpha"],
                     "reliable(joint mean-2SE > chance)": bool(rel)})
    out += ["## Concepts (val balanced accuracy) vs the inter-reader ceiling (train+val)", "", md(pd.DataFrame(crow)), "",
            "Per-value val AUC of each head is in results/lidc/attribution/seed*/cells.csv (head_val_auc_this_value).", ""]

    sae = [json.loads(p.read_text()) for p in sorted((R / "sae").glob("*/chosen.json"))]
    out += ["## SAE (rule fixed in advance: val FVU <= 0.20, sparsest wins)", "", md(pd.DataFrame(sae)), ""]
    us = pd.concat([pd.read_csv(p) for p in sorted((R / "units").glob("*/summary.csv"))])
    out += ["## Unit analysis (val AUC >= 0.70 holds up; controls: label shuffle, within-malignancy-class shuffle)", "",
            md(us[["backbone", "set", "units_alive", "n_holds_up", "ctrl_n_holds_up_mean", "ctrl_n_holds_up_p95",
                   "clsshuf_n_holds_up_mean", "clsshuf_n_holds_up_p95", "max_val_auc"]]), ""]
    cells = pd.concat([pd.read_csv(R / "attribution" / f"seed{s}" / "cells.csv").assign(seed=s) for s in L["seeds"]])
    ok = cells[cells.status == "ok"]
    agg = ok.groupby(["target", "label"]).agg(seeds_tested=("seed", "nunique"), top5_val_auc=("top_mean_val_auc", "mean"),
                                              null_p95=("null_p95", "mean"), passes_both=("passes_both", "sum"),
                                              pass_auc=("p_auc_bonf_ok", "sum"), pass_ablation=("p_ablation_bonf_ok", "sum"),
                                              top_units_firing_gt_half=("n_top_fire_gt_half", "mean")).reset_index()
    out += [f"## Attribution (top-5 by mean train contribution; {FX['n_null']} firing-matched random sets; "
            f"Bonferroni {FX['formula']})", "", md(agg),
            f"\nSkipped cells (< 10 pos/neg in train or val): {int((cells.status != 'ok').sum())}", ""]
    tops = pd.concat([pd.read_csv(R / "attribution" / f"seed{s}" / "top_units.csv").assign(seed=s) for s in L["seeds"]])
    hub = tops.groupby(["seed", "target", "unit"]).agg(n_cells=("label" if "label" in tops else "head", "size"),
                                                        fire_frac=("fire_frac_train", "first"),
                                                        best_label=("full_best_label", "first")).reset_index()
    hub = hub[(hub.n_cells >= 3) | (hub.fire_frac > 0.5)].sort_values(["seed", "target", "n_cells"], ascending=[True, True, False])
    out += ["## Hub units (in the top-5 of >= 3 cells, or firing on > 50% of train)", "", md(hub.head(40)), ""]
    flags = []
    clf_auc = runs[runs["mode"] == "clf"].dx_auc.mean()
    if clf_auc > 0.97:
        flags.append(f"classifier val AUC {clf_auc:.3f} is suspiciously high for LIDC malignancy - check for leakage.")
    if ref["dx_bal_acc"] > 0.95:
        flags.append("TRUE concepts nearly determine the label (reference > 0.95).")
    out += ["## Possible bugs / leaks (automatic checks + notes)", ""] + ([f"- {f}" for f in flags] or ["- none triggered by the automatic checks"]) + [
        "- Concept labels and malignancy come from the SAME radiologists' ratings of the same nodule; concept-to-label "
        "dependence is partly rater-driven, not only image-driven.", ""]
    out += ["## Deviations", "", (R / "DEVIATIONS.md").read_text(), "", "## Timing (driver log)", "",
            "```", (R / "driver_log.md").read_text() if (R / "driver_log.md").exists() else "", "```"]
    (R / "final_report.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:12]))


if __name__ == "__main__":
    main()
