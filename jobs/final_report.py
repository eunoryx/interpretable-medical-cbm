"""Tables for results/final_test/report.md: val (dry run, = saved val) vs test, per dataset. Sentences are added by hand."""
import json

import numpy as np
import pandas as pd

import config as C

FT = C.FINAL_TEST
OUT = FT["results"]


def ms(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if not len(x):
        return "–"
    return f"{x.mean():.3f}" + (f" ± {x.std():.3f}" if len(x) > 1 else "")


def table(val, test, ds, models, metrics):
    rows = []
    for m in models:
        v, t = val[(val.dataset == ds) & (val.model == m)], test[(test.dataset == ds) & (test.model == m)]
        for k in metrics:
            if k not in t.columns or pd.to_numeric(t[k], errors="coerce").dropna().empty:
                continue
            d = pd.to_numeric(t[k], errors="coerce").mean() - pd.to_numeric(v[k], errors="coerce").mean()
            rows.append(f"| {m} | {k.replace('dx_', 'dx ').replace('c_', 'concept ')} | {ms(v[k])} | {ms(t[k])} | {d:+.3f} |")
    return ["| model | metric | val | test | test − val |", "|---|---|---|---|---|"] + rows


def main():
    val = pd.read_csv(FT["dryrun_dir"] / "scores_val.csv"); test = pd.read_csv(OUT / "scores_test.csv")
    info = json.loads((OUT / "info_test.json").read_text())
    masks = json.loads((OUT / "test_masks.json").read_text()) if (OUT / "test_masks.json").exists() else {}
    cols = lambda ds: [c for c in test.columns if c.startswith("c_") and test[test.dataset == ds][c].notna().any()]
    txt = ["# Final test results (the one read of the test split)", "",
           "**Setup**",
           "- Frozen checkpoints and code: `results/FINAL_TEST_FREEZE.md`. Rules: `config.FINAL_TEST`. Log of the read: `results/final_test/TEST_READ.log`.",
           "- Val = the same code on the val split (`final_test_dryrun_val/`), which reproduces the saved val numbers.",
           "- Mean ± sd over seeds 0-2 (LIDC, Derm7pt) or over the 15 outer folds (BrEaST, where val = each fold's inner val).",
           "- Binary diagnosis: balanced accuracy at p ≥ 0.5, plus AUC. Derm7pt: 5-class balanced accuracy, accuracy, and macro one-vs-rest AUC. Concepts: balanced accuracy.", ""]
    txt += ["## LIDC (malignancy, nodule level)", "",
            f"Test nodules: {info.get('lidc_n')} ({info.get('lidc_n_malignant')} malignant). Concept values outside the val vocabulary: {info.get('lidc_unmapped_concept_values')}.", ""]
    txt += table(val, test, "lidc", ["joint_lam0.1", "classifier", "independent", "true_concepts_ref", "seg_b2_mu1"],
                 ["dx_bal_acc", "dx_auc", "dice_centre"])
    txt += ["", "Concept heads (LIDC):", ""] + table(val, test, "lidc", ["joint_lam0.1", "independent", "seg_b2_mu1"], cols("lidc"))
    seg = test[(test.dataset == "lidc") & (test.model == "seg_b2_mu1")]
    if len(seg):
        txt += ["", f"Segmentation test masks: {int(seg.n_with_mask.iloc[0])} of {int(seg.n_total.iloc[0])} test nodules "
                f"(cluster-check failures skipped: {len(masks.get('cluster_mismatch_skipped', []))}; empty centre slice: {masks.get('empty_centre_slice')})."]
    txt += ["", "LIDC_SENTENCES", "", "## Derm7pt (5-class diagnosis)", "",
            f"Test images: {info.get('derm7pt_n')}. Concept values unseen in train: {info.get('derm7pt_unseen_concept_values')}.", ""]
    txt += table(val, test, "derm7pt", ["joint_lam0.1", "classifier", "independent", "true_concepts_ref"], ["dx_bal_acc", "dx_acc", "dx_auc"])
    txt += ["", "Concept heads (Derm7pt):", ""] + table(val, test, "derm7pt", ["joint_lam0.1", "independent"], cols("derm7pt"))
    tb = pd.DataFrame(info.get("breast_testable", [])).drop(columns=["fold"], errors="ignore").sum()
    txt += ["", "DERM_SENTENCES", "", "## BrEaST (malignancy, 15 outer test folds)", ""]
    txt += table(val, test, "breast", ["joint_lam0.1", "joint_lam1", "joint_lam10", "classifier", "independent", "true_concepts_ref"],
                 ["dx_bal_acc", "dx_auc"])
    txt += ["", "Concept heads (BrEaST; mean over all 15 folds; folds with ≥ 10 positive and negative test cases per value: "
            + ", ".join(f"{k} {int(v)}" for k, v in tb.items()) + "):", ""]
    txt += table(val, test, "breast", ["joint_lam0.1", "joint_lam1", "joint_lam10", "independent"], cols("breast"))
    txt += ["", "BREAST_SENTENCES", ""]
    (OUT / "report_tables.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
