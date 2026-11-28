"""BrEaST concept-head attribution for one fold (same method as concept_attribution.py).

    python -m breast.attribution --repeat 0 --fold 0

Targets per fold: Study 1 probe (post-hoc logistic probes on the classifier's inner-train features), joint CBM
(chosen lambda), independent CBM. Exact linear decomposition of each head's margin into SAE unit terms; top-5
units on INNER TRAIN; scored on INNER VAL against a firing-rate-matched random null (10k) and an ablation null.
Cells = every value except index 0 of each non-descriptive head (12). Bonferroni 0.05 / 36 per test.
Top units firing on > 50% of inner-train images are flagged. Also writes the linear-probe baseline table
(probe on each backbone vs CBM head vs top-5 SAE AUC).
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from analyze_units import activations, auc_matrix, valid
from breast.meta import HEADS, concept_index
from breast.train import load_backbone, tag
from breast.units import load_fold
from concept_attribution import margin_vec, matched_null, softmax, unit_auc

B = C.BREAST
AT = C.ATTRIBUTION
TESTED = [h for h in HEADS if h not in B["descriptive_heads"]]


def cbm_heads(r, f, name):
    model, _ = load_backbone(r, f, name, "cpu")
    return {h: (model.heads[j].weight.detach().numpy().astype(np.float64),
                model.heads[j].bias.detach().numpy().astype(np.float64)) for j, h in enumerate(HEADS)}


def probe_heads(f_tr, cidx_tr):
    heads = {}
    for j, h in enumerate(HEADS):
        lr = LogisticRegression(C=AT["probe_C"], max_iter=AT["probe_max_iter"])
        lr.fit(f_tr, cidx_tr[:, j])
        W, b = lr.coef_, lr.intercept_
        if W.shape[0] == 1:
            W, b = np.vstack([-W / 2, W / 2]), np.array([-b[0] / 2, b[0] / 2])
        heads[h] = (W.astype(np.float64), b.astype(np.float64))
    return heads


def analyse(r, f, target, backbone, head_src, rng):
    f_tr, f_va, tr, va, ck = load_fold(r, f, backbone)
    cidx_tr, cidx_va = concept_index(tr), concept_index(va)
    a_tr, a_va = activations(ck, f_tr).astype(np.float64), activations(ck, f_va).astype(np.float64)
    s = np.asarray(ck["norm"]["scale"], dtype=np.float64)
    D = ck["state_dict"]["dec.weight"].numpy().astype(np.float64)
    SD = s[:, None] * D
    z_tr = (f_tr - ck["norm"]["mean"]) / ck["norm"]["scale"]
    dbias = ck["state_dict"]["dec.bias"].numpy().astype(np.float64)
    err_tr = (z_tr - (a_tr @ D.T + dbias)) * s
    fires = (a_tr > 0).mean(0)
    alive = fires > 0
    ud = B["results"] / "units" / tag(r, f) / backbone
    units_full = pd.read_csv(ud / "units_full.csv").set_index("unit")
    units_grp = pd.read_csv(ud / "units_grouped.csv").set_index("unit")
    heads = probe_heads(f_tr, cidx_tr) if head_src == "probe" else cbm_heads(r, f, backbone)

    cells, tops, head_rows = [], [], []
    for j, h in enumerate(HEADS):
        W, b = heads[h]
        logits_va = f_va @ W.T + b
        head_bal = balanced_accuracy_score(cidx_va[:, j], logits_va.argmax(1))
        head_rows.append({"fold": tag(r, f), "target": target, "head": h, "head_kind": head_src,
                          "val_bal_acc": head_bal})
        if h not in TESTED:
            continue
        M = W @ SD
        group = "main" if h in B["main_heads"] else "weak"
        for v, val in enumerate(B["concepts"][h]):
            if v == 0:
                continue
            y_tr, y_va = (cidx_tr[:, j] == v).astype(np.int8), (cidx_va[:, j] == v).astype(np.int8)
            label = f"{h}={val}"
            base = {"fold": tag(r, f), "target": target, "group": group, "head": h, "value": val, "label": label,
                    "train_pos": int(y_tr.sum()), "val_pos": int(y_va.sum()), "head_val_bal_acc": head_bal}
            if not (valid(y_tr) and valid(y_va)):
                cells.append({**base, "status": f"skipped (<{C.ANALYSIS['min_positives']} pos or neg)"})
                continue
            g, c0 = margin_vec(W, b, v)
            u = SD.T @ g
            contrib = a_tr * u
            imp = contrib.mean(0)
            top = [int(t) for t in np.argsort(-imp)[:AT["top_k"]] if imp[t] > 0]
            m_tr = f_tr @ g + c0
            err_part = err_tr @ g
            const = g @ (ck["norm"]["mean"] + s * dbias) + c0
            gap = np.abs(const + contrib.sum(1) + err_part - m_tr).max()
            assert gap < 1e-3 * (1 + np.abs(m_tr).max()), f"decomposition not exact ({gap})"
            pos_mass = imp[imp > 0].sum()
            auc_tr_all, auc_va_all = unit_auc(a_tr, y_tr), unit_auc(a_va, y_va)
            T = []
            for rk, t in enumerate(top, 1):
                fl, gl = units_full.loc[t], units_grp.loc[t]
                T.append({"fold": tag(r, f), "target": target, "head": h, "value": val, "rank": rk, "unit": t,
                          "importance": imp[t], "share_of_pos_mass": imp[t] / pos_mass, "fire_frac_train": fires[t],
                          "flag_fires_gt_half": bool(fires[t] > AT["flag_fire_frac"]),
                          "val_auc_this_label": auc_va_all[t], "full_best_label": fl.best_label,
                          "full_val_auc": fl.val_auc, "full_same_item": str(fl.best_label).split("=")[0] == h,
                          "full_same_value": fl.best_label == label,
                          "full_holds_up": bool(fl.val_auc >= C.ANALYSIS["holds_up_auc"]),
                          "grouped_best_label": gl.best_label, "grouped_same_item": str(gl.best_label).split("=")[0] == h})
            tops += T
            best5 = np.argsort(-np.where(alive, auc_tr_all, -np.inf))[:AT["top_k"]]
            real = auc_va_all[top].mean()
            null_sets = matched_null(np.array(top), fires, alive, rng, AT["n_null"])
            null = auc_va_all[null_sets].mean(1)

            def ablate(units_2d):
                A_ = a_va[:, units_2d]
                Mk = M[:, units_2d]
                return logits_va[None] - np.einsum("nbk,vbk->bnv", A_, Mk)

            def scores(lg):
                p = softmax(lg.reshape(-1, lg.shape[-1])).reshape(lg.shape)[..., v]
                return auc_matrix(rankdata(p.T, axis=0), y_va[:, None])[0]
            auc0 = roc_auc_score(y_va, softmax(logits_va)[:, v])
            lg_top = ablate(np.array(top)[None])
            drop_auc = auc0 - scores(lg_top)[0]
            null_drop = np.concatenate([auc0 - scores(ablate(null_sets[i:i + 1000]))
                                        for i in range(0, len(null_sets), 1000)])
            cells.append({**base, "status": "ok", "top_units": " ".join(map(str, top)),
                          "n_top_fire_gt_half": sum(t["flag_fires_gt_half"] for t in T),
                          "n_top_full_same_item": sum(t["full_same_item"] for t in T),
                          "n_top_full_same_value_holds_up": sum(t["full_same_value"] and t["full_holds_up"] for t in T),
                          "top_share_of_pos_mass": sum(t["share_of_pos_mass"] for t in T),
                          "err_var_share_train": float(np.var(err_part) / np.var(m_tr)),
                          "top_mean_val_auc": real, "best_train_auc5_mean_val_auc": auc_va_all[best5].mean(),
                          "null_mean_val_auc_p95": float(np.quantile(null, 0.95)),
                          "p_auc": float((1 + (null >= real).sum()) / (1 + len(null))),
                          "head_val_auc_this_value": auc0, "ablation_drop_auc": drop_auc,
                          "null_drop_auc_p95": float(np.quantile(null_drop, 0.95)),
                          "p_ablation": float((1 + (null_drop >= drop_auc).sum()) / (1 + len(null_drop)))})
    return pd.DataFrame(cells), pd.DataFrame(tops), pd.DataFrame(head_rows)


def probe_baseline(r, f, backbones):
    """Linear probe on each backbone's inner-train features vs the CBM head (inner-val balanced accuracy)."""
    rows = []
    for name in backbones:
        f_tr, f_va, tr, va, _ = load_fold(r, f, name)
        ct, cv = concept_index(tr), concept_index(va)
        ph = probe_heads(f_tr, ct)
        cbm = cbm_heads(r, f, name) if name != "classifier" else None
        for j, h in enumerate(HEADS):
            W, b = ph[h]
            row = {"fold": tag(r, f), "backbone": name, "head": h,
                   "probe_val_bal_acc": balanced_accuracy_score(cv[:, j], (f_va @ W.T + b).argmax(1))}
            if cbm:
                W2, b2 = cbm[h]
                row["cbm_head_val_bal_acc"] = balanced_accuracy_score(cv[:, j], (f_va @ W2.T + b2).argmax(1))
            rows.append(row)
    return pd.DataFrame(rows)


def run(r, f):
    out = B["results"] / "attribution" / tag(r, f)
    if (out / "cells.csv").exists():
        print(f"{out} done already, skipping")
        return
    lam = json.loads((B["results"] / "runs" / tag(r, f) / "chosen_lambda.json").read_text())["lam"]
    joint = f"joint_lam{lam:g}"
    targets = {"study1_probe": ("classifier", "probe"), "cbm_joint": (joint, "cbm"),
               "cbm_independent": ("independent", "cbm")}
    rng = np.random.default_rng(C.SEED)
    allc, allt, allh = [], [], []
    for t, (bk, src) in targets.items():
        c, tp, hd = analyse(r, f, t, bk, src, rng)
        allc.append(c); allt.append(tp); allh.append(hd)
    cells, tops, heads = pd.concat(allc), pd.concat(allt), pd.concat(allh)
    m = B["bonferroni_m"]
    ok = cells.status == "ok"
    for p in ("p_auc", "p_ablation"):
        cells[f"{p}_bonferroni_ok"] = np.where(ok, cells[p] <= AT["alpha"] / m, np.nan)
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "cells.csv", index=False)
    tops.to_csv(out / "top_units.csv", index=False)
    heads.to_csv(out / "head_accuracy.csv", index=False)
    pb = probe_baseline(r, f, ["classifier", joint, "independent"])
    pb.to_csv(out / "probe_baseline.csv", index=False)
    (out / "run_info.json").write_text(json.dumps({"fold": tag(r, f), "targets": targets, "bonferroni_m": m,
                                                   "parts_read": ["inner_train", "inner_val"]}, indent=2))
    print(f"\n##### attribution {tag(r, f)}: Bonferroni threshold 0.05/{m} = {0.05 / m:.5f}; "
          f"smallest attainable p = {1 / (1 + AT['n_null']):.5f}")
    cols = ["target", "head", "value", "val_pos", "n_top_fire_gt_half", "n_top_full_same_item",
            "top_mean_val_auc", "null_mean_val_auc_p95", "p_auc", "p_auc_bonferroni_ok", "ablation_drop_auc",
            "null_drop_auc_p95", "p_ablation", "p_ablation_bonferroni_ok"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(cells[ok][cols].to_string(index=False))
        sk = cells[~ok]
        print(f"skipped cells: {len(sk)}: " + ", ".join(f"{x.target}:{x.label} (val {x.val_pos})" for x in sk.itertuples()))
        print("\nhead inner-val balanced accuracy:")
        print(heads.pivot(index="head", columns="target", values="val_bal_acc").loc[HEADS].to_string())
        print("\nlinear-probe baseline (inner val):")
        print(pb.pivot(index="head", columns="backbone").loc[HEADS].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args()
    run(a.repeat, a.fold)
