"""BrEaST unit analysis for one fold and backbone (same rules as analyze_units.py / within_dx.py):
best label per unit chosen on INNER TRAIN, scored on INNER VAL; holds up if inner-val AUC >= 0.70;
labels with < 10 positives or negatives in a part are skipped there; 200 label shuffles (one permutation for
all labels); within-class check (within benign / within malignant) with stratified bootstrap CI, permutation
null and the whole search rerun with labels shuffled within class.

    python -m breast.units --repeat 0 --fold 0 --backbone classifier
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

import config as C
from analyze_units import activations, analyse_set, auc_matrix, valid
from breast.meta import concept_labels
from breast.train import tag, training_parts
from within_dx import boot_ci, perm_null, stratified_control

B = C.BREAST
A = C.ANALYSIS


def load_fold(r, f, name):
    d = B["feats"] / tag(r, f) / name
    tr_np, va_np = np.load(d / "inner_train.npz", allow_pickle=True), np.load(d / "inner_val.npz", allow_pickle=True)
    tr, va = training_parts(r, f)
    assert (tr_np["case_id"] == tr.case_id.to_numpy()).all() and (va_np["case_id"] == va.case_id.to_numpy()).all()
    ck = torch.load(B["ckpts"] / "sae" / tag(r, f) / name / "sae_best.pt", map_location="cpu", weights_only=False)
    return tr_np["feats"], va_np["feats"], tr, va, ck


def label_sets(tr, va):
    lt, lv = concept_labels(tr), concept_labels(va)
    return {s: {k: (lt[s][k], lv[s][k]) for k in lt[s]} for s in ("full", "grouped")}


def within_class(pairs, act_tr, act_va, tr, va, sets, rng):
    rows = []
    for pr in pairs.itertuples():
        for split, act, df in (("inner_train", act_tr, tr), ("inner_val", act_va, va)):
            x_all = act[:, pr.unit]
            y_all = sets[pr.set][pr.label][0 if split == "inner_train" else 1]
            for ci, cname in enumerate(B["classes"]):
                m = df.label.to_numpy() == ci
                x, y = x_all[m], y_all[m].astype(np.int8)
                row = {"unit": pr.unit, "set": pr.set, "label": pr.label, "split": split, "class": cname,
                       "n": int(m.sum()), "n_pos": int(y.sum()), "n_neg": int(m.sum() - y.sum())}
                if not valid(y):
                    rows.append({**row, "status": f"skipped (<{A['min_positives']} pos or neg)"})
                    continue
                auc = auc_matrix(rankdata(x)[:, None], y[:, None])[0, 0]
                lo, hi = boot_ci(x, y, rng, A["within_dx_n_boot"])
                null = perm_null(x, y, rng, A["within_dx_n_perm"])
                rows.append({**row, "status": "ok", "auc": auc, "ci_lo": lo, "ci_hi": hi,
                             "perm_null_p95": float(np.quantile(null, 0.95)),
                             "perm_p": float((1 + (null >= auc).sum()) / (1 + len(null)))})
    return pd.DataFrame(rows)


def run(r, f, name):
    out = B["results"] / "units" / tag(r, f) / name
    if (out / "summary.csv").exists():
        print(f"{out} done already, skipping")
        return pd.read_csv(out / "summary.csv")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    f_tr, f_va, tr, va, ck = load_fold(r, f, name)
    act_tr, act_va = activations(ck, f_tr), activations(ck, f_va)
    alive = (act_tr > 0).any(0)
    R_tr, R_va = rankdata(act_tr, axis=0), rankdata(act_va, axis=0)
    sets = label_sets(tr, va)
    labels_df = pd.DataFrame([{"set": s, "label": k, "train_pos": int(a.sum()), "val_pos": int(b.sum()),
                               "used_train": valid(a), "used_val": valid(b)}
                              for s, d in sets.items() for k, (a, b) in d.items()])
    labels_df.to_csv(out / "labels_used.csv", index=False)
    # class context: each unit's AUC for malignant (info only)
    mal_auc = auc_matrix(R_tr, tr.label.to_numpy()[:, None].astype(np.int8))[0]
    thr, summ, units_all = A["holds_up_auc"], [], {}
    best_rows = []
    for s, labels in sets.items():
        units, ctrl, auc_tr, names = analyse_set(s, labels, R_tr, R_va, alive, rng)
        # per label: unit with the highest INNER-TRAIN AUC for that label, and its inner-val AUC
        for li, lab in enumerate(names):
            u = int(np.argmax(np.where(alive, auc_tr[li], -np.inf)))
            yv = labels[lab][1]
            va_auc = auc_matrix(R_va[:, [u]], yv[:, None].astype(np.int8))[0, 0] if valid(yv) else np.nan
            best_rows.append({"set": s, "label": lab, "unit": u, "train_auc": auc_tr[li, u], "val_auc": va_auc})
        units["fires_train"], units["fires_val"] = (act_tr > 0).sum(0), (act_va > 0).sum(0)
        units["fire_frac_train"] = units["fires_train"] / len(act_tr)
        units["malignant_auc_train"] = mal_auc
        units.to_csv(out / f"units_{s}.csv", index=False)
        ctrl.to_csv(out / f"shuffle_control_{s}.csv", index=False)
        units_all[s] = units
        hu = units[units.val_auc >= thr]
        summ.append({"set": s, "units_alive": int(alive.sum()),
                     "labels_used_train": int(labels_df.query("set == @s").used_train.sum()),
                     "labels_used_val": int((labels_df.query("set == @s").used_train & labels_df.query("set == @s").used_val).sum()),
                     "max_train_auc": units.train_auc.max(), "n_holds_up": len(hu), "max_val_auc": units.val_auc.max(),
                     "ctrl_n_holds_up_mean": ctrl.n_holds_up.mean(), "ctrl_n_holds_up_p95": ctrl.n_holds_up.quantile(0.95),
                     "ctrl_n_holds_up_max": ctrl.n_holds_up.max(),
                     "ctrl_max_val_auc_p95": ctrl.max_val_auc.quantile(0.95)})
    summary = pd.DataFrame(summ)
    pd.DataFrame(best_rows).to_csv(out / "best_unit_per_label.csv", index=False)

    # within-class (benign / malignant)
    units = pd.concat(units_all.values())
    pairs = units[units.val_auc >= thr][["unit", "set", "best_label", "train_auc", "val_auc"]] \
        .rename(columns={"best_label": "label"}).reset_index(drop=True)
    wc = within_class(pairs, act_tr, act_va, tr, va, sets, rng)
    wc.to_csv(out / "within_class.csv", index=False)
    dtr, dva = tr.label.to_numpy(), va.label.to_numpy()
    ctrl = pd.concat([stratified_control(s, sets[s], R_tr, R_va, dtr, dva, alive, rng) for s in sets])
    ctrl.to_csv(out / "class_stratified_control.csv", index=False)
    cs = ctrl.groupby("set", sort=False).n_holds_up.agg(["mean", lambda x: x.quantile(0.95), "max"])
    cs.columns = ["clsshuf_n_holds_up_mean", "clsshuf_n_holds_up_p95", "clsshuf_n_holds_up_max"]
    summary = summary.merge(cs, left_on="set", right_index=True)
    summary.insert(0, "backbone", name)
    summary.insert(0, "fold", tag(r, f))
    summary.to_csv(out / "summary.csv", index=False)
    (out / "run_info.json").write_text(json.dumps({"fold": tag(r, f), "backbone": name, "sae_d_hidden": ck["d_hidden"],
                                                   "sae_l1": ck["l1"], "parts_read": ["inner_train", "inner_val"],
                                                   "analysis_config": A}, indent=2, default=str))
    print(f"\n##### units {tag(r, f)} {name} (SAE d{ck['d_hidden']} l1 {ck['l1']:g}, alive {alive.sum()})")
    print(summary.drop(columns=["fold", "backbone"]).T.to_string())
    skipped = labels_df[~labels_df.used_train | ~labels_df.used_val]
    print("labels skipped (<10 pos/neg): " + ", ".join(f"{x.label}[{'train' if not x.used_train else 'val'} "
                                                       f"{x.train_pos if not x.used_train else x.val_pos}]"
                                                       for x in skipped[skipped.set == 'full'].itertuples()))
    for s in sets:
        u = units_all[s].sort_values("val_auc", ascending=False)
        u = u[u.val_auc >= thr]
        print(f"{s}: holds up {len(u)}: {u.best_label.value_counts().to_dict()}")
    okw = wc[wc.status == "ok"] if "status" in wc else wc
    if len(okw):
        print(f"within-class cells scored: {len(okw)} (of {len(wc)}); inner-val cells with perm_p < 0.05: "
              f"{int(((okw.split == 'inner_val') & (okw.perm_p < 0.05)).sum())} of {int((okw.split == 'inner_val').sum())}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--backbone", required=True)
    a = ap.parse_args()
    run(a.repeat, a.fold, a.backbone)
