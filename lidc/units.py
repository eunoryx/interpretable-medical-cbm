"""LIDC unit analysis for one backbone (rules = analyze_units.py / within_dx.py): train-best label per unit,
val AUC >= 0.70 holds up, < 10 pos/neg skipped, 200 label shuffles; within-malignancy-class check (benign /
malignant) with bootstrap CI, permutation null and the search rerun with labels shuffled within class.

    python -m lidc.units --backbone classifier_seed0
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

import config as C
from analyze_units import activations, analyse_set, auc_matrix, valid
from lidc.table import CLASSES, analysis
from within_dx import boot_ci, perm_null, stratified_control

L = C.LIDC
A = C.ANALYSIS


def labels(df, kept, vocab, ref):
    full = {f"{k}={v}": (df[k + "_g"] == v).to_numpy().astype(np.int8) for k in kept for v in vocab[k]}
    grouped = {f"{k}:not{ref[k]}": (df[k + "_g"] != ref[k]).to_numpy().astype(np.int8) for k in kept}
    return {"full": full, "grouped": grouped}


def load(name):
    d = L["feats"] / name
    lab, kept, vocab = analysis()
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    a, b = np.load(d / "train.npz"), np.load(d / "val.npz")
    assert (a["case_id"] == tr.case_id.to_numpy()).all() and (b["case_id"] == va.case_id.to_numpy()).all()
    ck = torch.load(L["ckpts"] / "sae" / name / "sae_best.pt", map_location="cpu", weights_only=False)
    return a["feats"], b["feats"], tr, va, kept, vocab, ck


def run(name):
    out = L["results"] / "units" / name
    if (out / "summary.csv").exists():
        print(f"{name}: units done, skipping"); return
    out.mkdir(parents=True, exist_ok=True)
    ref = {k: int(v) for k, v in L["cells_fixed"]["reference"].items()}
    rng = np.random.default_rng(C.SEED)
    f_tr, f_va, tr, va, kept, vocab, ck = load(name)
    act_tr, act_va = activations(ck, f_tr), activations(ck, f_va)
    alive = (act_tr > 0).any(0)
    R_tr, R_va = rankdata(act_tr, axis=0), rankdata(act_va, axis=0)
    lt, lv = labels(tr, kept, vocab, ref), labels(va, kept, vocab, ref)
    sets = {s: {k: (lt[s][k], lv[s][k]) for k in lt[s]} for s in lt}
    lab_df = pd.DataFrame([{"set": s, "label": k, "train_pos": int(a.sum()), "val_pos": int(b.sum()),
                            "used_train": valid(a), "used_val": valid(b)} for s, d in sets.items() for k, (a, b) in d.items()])
    lab_df.to_csv(out / "labels_used.csv", index=False)
    mal_auc = auc_matrix(R_tr, tr.label.to_numpy()[:, None].astype(np.int8))[0]
    thr, summ, ua, best = A["holds_up_auc"], [], {}, []
    for s, labs in sets.items():
        units, ctrl, auc_tr, names = analyse_set(s, labs, R_tr, R_va, alive, rng)
        for li, lb in enumerate(names):
            u = int(np.argmax(np.where(alive, auc_tr[li], -np.inf))); yv = labs[lb][1]
            best.append({"set": s, "label": lb, "unit": u, "train_auc": auc_tr[li, u],
                         "val_auc": auc_matrix(R_va[:, [u]], yv[:, None])[0, 0] if valid(yv) else np.nan})
        units["fires_train"], units["fire_frac_train"] = (act_tr > 0).sum(0), (act_tr > 0).mean(0)
        units["malignant_auc_train"] = mal_auc
        units.to_csv(out / f"units_{s}.csv", index=False); ctrl.to_csv(out / f"shuffle_control_{s}.csv", index=False)
        ua[s] = units
        summ.append({"set": s, "units_alive": int(alive.sum()), "n_holds_up": int((units.val_auc >= thr).sum()),
                     "max_val_auc": units.val_auc.max(), "ctrl_n_holds_up_mean": ctrl.n_holds_up.mean(),
                     "ctrl_n_holds_up_p95": ctrl.n_holds_up.quantile(0.95), "ctrl_max_val_auc_p95": ctrl.max_val_auc.quantile(0.95)})
    pd.DataFrame(best).to_csv(out / "best_unit_per_label.csv", index=False)
    summary = pd.DataFrame(summ)
    allu = pd.concat(ua.values())
    pairs = allu[allu.val_auc >= thr][["unit", "set", "best_label", "val_auc"]].rename(columns={"best_label": "label"})
    rows = []
    for pr in pairs.itertuples():
        for split, act, df in (("train", act_tr, tr), ("val", act_va, va)):
            y_all = sets[pr.set][pr.label][0 if split == "train" else 1]
            for ci, cn in enumerate(CLASSES):
                msk = df.label.to_numpy() == ci
                x, y = act[msk, pr.unit], y_all[msk].astype(np.int8)
                row = {"unit": pr.unit, "set": pr.set, "label": pr.label, "split": split, "class": cn,
                       "n_pos": int(y.sum()), "n_neg": int(msk.sum() - y.sum())}
                if not valid(y):
                    rows.append({**row, "status": "skipped"}); continue
                auc = auc_matrix(rankdata(x)[:, None], y[:, None])[0, 0]
                lo, hi = boot_ci(x, y, rng, A["within_dx_n_boot"]); null = perm_null(x, y, rng, A["within_dx_n_perm"])
                rows.append({**row, "status": "ok", "auc": auc, "ci_lo": lo, "ci_hi": hi,
                             "perm_p": float((1 + (null >= auc).sum()) / (1 + len(null)))})
    pd.DataFrame(rows).to_csv(out / "within_class.csv", index=False)
    dtr, dva = tr.label.to_numpy(), va.label.to_numpy()
    cc = pd.concat([stratified_control(s, sets[s], R_tr, R_va, dtr, dva, alive, rng) for s in sets])
    cc.to_csv(out / "class_stratified_control.csv", index=False)
    cs = cc.groupby("set", sort=False).n_holds_up.agg(["mean", lambda x: x.quantile(0.95)])
    cs.columns = ["clsshuf_n_holds_up_mean", "clsshuf_n_holds_up_p95"]
    summary = summary.merge(cs, left_on="set", right_index=True)
    summary.insert(0, "backbone", name); summary.to_csv(out / "summary.csv", index=False)
    (out / "run_info.json").write_text(json.dumps({"sae_d_hidden": ck["d_hidden"], "sae_l1": ck["l1"], "splits_read": ["train", "val"]}))
    print(f"units {name}: " + "; ".join(f"{r.set} holds up {r.n_holds_up} (shuffle p95 {r.ctrl_n_holds_up_p95:.0f}, "
                                        f"within-class shuffle p95 {r.clsshuf_n_holds_up_p95:.0f})" for r in summary.itertuples()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True)
    run(ap.parse_args().backbone)
