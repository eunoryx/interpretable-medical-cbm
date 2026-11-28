"""LIDC SHAPE part A (CPU): concepts from reader-outline shape features (A1), frozen joint-CBM features (A2), and both
(A3). C by 5-fold patient-grouped CV on TRAIN; report VAL. Compared with the main joint CBM heads (same seeds).
Pre-registered in config.LIDC_SHAPE. Test never read.

    python -m lidc.shape_probe
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from lidc.table import analysis

warnings.filterwarnings("ignore")
L, S = C.LIDC, C.LIDC_SHAPE
OUT = S["results"]


def fit(Xtr, ytr, groups):
    best = None
    for c in S["a_C_grid"]:
        sc = []
        for a, b in GroupKFold(S["a_cv_folds"]).split(Xtr, ytr, groups):
            if len(np.unique(ytr[a])) < len(np.unique(ytr)):
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
            sc.append(balanced_accuracy_score(ytr[b], m.fit(Xtr[a], ytr[a]).predict(Xtr[b])))
        if best is None or np.mean(sc) > best[1]:
            best = (c, np.mean(sc))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best[0], class_weight="balanced", max_iter=5000))
    return m.fit(Xtr, ytr), best[0]


def main():
    lab, kept, vocab = analysis()
    sf = pd.read_csv(OUT / "shape_features.csv")
    fcols = [c for c in sf.columns if c not in ("file", "split", "patient_id")]
    lab = lab.merge(sf[["file"] + fcols], on="file", how="left", validate="1:1")
    assert lab[fcols].notna().all().all()
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    lam = json.loads((L["results"] / "runs" / "chosen_lambda.json").read_text())["lam"]
    assert lam == S["b_lambda"]
    feats = {}
    for s in L["seeds"]:
        d = L["feats"] / f"joint_lam{lam:g}_seed{s}"
        a, b = np.load(d / "train.npz"), np.load(d / "val.npz")
        assert (a["case_id"] == tr.case_id.to_numpy()).all() and (b["case_id"] == va.case_id.to_numpy()).all()
        feats[s] = (a["feats"], b["feats"])
    G = tr.patient_id.to_numpy()
    rows = []
    for k in kept + ["malignancy"]:
        ycol = "label" if k == "malignancy" else k + "_idx"
        ytr, yva = tr[ycol].to_numpy(), va[ycol].to_numpy()
        m, c = fit(tr[fcols].to_numpy(), ytr, G)
        p = m.predict_proba(va[fcols].to_numpy())
        r = {"concept": k, "method": "A1 shape features (reader outlines)", "seed": "-", "C": c,
             "val_bal_acc": balanced_accuracy_score(yva, p.argmax(1))}
        if k == "malignancy":
            r["val_auc"] = roc_auc_score(yva, p[:, 1])
        rows.append(r)
        if k == "malignancy":
            continue
        for s in L["seeds"]:
            ftr, fva = feats[s]
            for name, Xa, Xb in (("A2 joint-CBM features", ftr, fva),
                                 ("A3 joint-CBM features + shape", np.c_[ftr, tr[fcols]], np.c_[fva, va[fcols]])):
                m, c = fit(Xa, ytr, G)
                rows.append({"concept": k, "method": name, "seed": s, "C": c,
                             "val_bal_acc": balanced_accuracy_score(yva, m.predict(Xb))})
            res = json.loads((L["results"] / "runs" / f"joint_lam{lam:g}_seed{s}" / "result.json").read_text())
            rows.append({"concept": k, "method": "main joint CBM head", "seed": s, "C": None, "val_bal_acc": res[f"c_{k}"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "A_per_seed.csv", index=False)
    # decision rule (config.LIDC_SHAPE): better than the main joint head in 3/3 seeds AND mean gain >= min_gain
    base = df[df.method == "main joint CBM head"].set_index(["concept", "seed"]).val_bal_acc
    summ = []
    for (k, meth), g in df[df.concept != "malignancy"].groupby(["concept", "method"]):
        b = base.loc[k]
        if meth.startswith("A1"):
            gains = float(g.val_bal_acc.iloc[0]) - b.to_numpy()
        else:
            gains = g.set_index("seed").val_bal_acc.loc[b.index].to_numpy() - b.to_numpy()
        summ.append({"concept": k, "primary": k in S["primary_concepts"], "method": meth,
                     "val_bal_acc_mean": g.val_bal_acc.mean(), "val_bal_acc_sd": g.val_bal_acc.std() if len(g) > 1 else 0.0,
                     "gain_vs_joint_mean": gains.mean() if not meth.startswith("main") else 0.0,
                     "seeds_better": int((gains > 0).sum()) if not meth.startswith("main") else None,
                     "improves (3/3 and >= %.2f)" % S["min_gain"]: bool((gains > 0).all() and gains.mean() >= S["min_gain"])
                     if not meth.startswith("main") else None})
    sm = pd.DataFrame(summ).sort_values(["primary", "concept", "method"], ascending=[False, True, True])
    sm.to_csv(OUT / "A_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(sm.round(3).to_string(index=False))
    print("\nmalignancy from shape features only:", df[df.concept == "malignancy"][["val_bal_acc", "val_auc", "C"]].round(3).to_dict("records"))


if __name__ == "__main__":
    main()
