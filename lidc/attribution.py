"""LIDC concept-head attribution, one seed (method = concept_attribution.py). Cells, reference values, n_null and
Bonferroni m come from config.LIDC['cells_fixed'] (fixed before any model trained).

    python -m lidc.attribution --seed 0
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from analyze_units import activations, auc_matrix, valid
from concept_attribution import margin_vec, matched_null, softmax, unit_auc
from lidc.train import load_backbone, name_of
from lidc.units import load

L = C.LIDC
AT = C.ATTRIBUTION
FX = L["cells_fixed"]


def heads_cbm(name, kept):
    m, _ = load_backbone(name, "cpu")
    return {k: (m.heads[j].weight.detach().numpy().astype(np.float64), m.heads[j].bias.detach().numpy().astype(np.float64))
            for j, k in enumerate(kept)}


def heads_probe(f_tr, tr, kept):
    out = {}
    for k in kept:
        lr = LogisticRegression(C=AT["probe_C"], max_iter=AT["probe_max_iter"]).fit(f_tr, tr[k + "_idx"])
        W, b = lr.coef_, lr.intercept_
        if W.shape[0] == 1:
            W, b = np.vstack([-W / 2, W / 2]), np.array([-b[0] / 2, b[0] / 2])
        out[k] = (W.astype(np.float64), b.astype(np.float64))
    return out


def analyse(target, backbone, src, rng):
    f_tr, f_va, tr, va, kept, vocab, ck = load(backbone)
    a_tr, a_va = activations(ck, f_tr).astype(np.float64), activations(ck, f_va).astype(np.float64)
    s = np.asarray(ck["norm"]["scale"], dtype=np.float64)
    D = ck["state_dict"]["dec.weight"].numpy().astype(np.float64); SD = s[:, None] * D
    db = ck["state_dict"]["dec.bias"].numpy().astype(np.float64)
    err_tr = ((f_tr - ck["norm"]["mean"]) / ck["norm"]["scale"] - (a_tr @ D.T + db)) * s
    fires = (a_tr > 0).mean(0); alive = fires > 0
    ud = L["results"] / "units" / backbone
    uf = pd.read_csv(ud / "units_full.csv").set_index("unit")
    hd = heads_probe(f_tr, tr, kept) if src == "probe" else heads_cbm(backbone, kept)
    cells, tops, hrows = [], [], []
    for k in kept:
        W, b = hd[k]; yi_tr, yi_va = tr[k + "_idx"].to_numpy(), va[k + "_idx"].to_numpy()
        lv = f_va @ W.T + b
        hb = balanced_accuracy_score(yi_va, lv.argmax(1))
        hrows.append({"target": target, "head": k, "val_bal_acc": hb})
        M = W @ SD
        for vi, val in enumerate(vocab[k]):
            if f"{k}={val}" not in FX["cells"]:
                continue
            ytr, yva = (yi_tr == vi).astype(np.int8), (yi_va == vi).astype(np.int8)
            base = {"target": target, "head": k, "value": val, "label": f"{k}={val}", "train_pos": int(ytr.sum()),
                    "val_pos": int(yva.sum()), "head_val_bal_acc": hb}
            if not (valid(ytr) and valid(yva)):
                cells.append({**base, "status": "skipped"}); continue
            g, c0 = margin_vec(W, b, vi)
            contrib = a_tr * (SD.T @ g); imp = contrib.mean(0)
            top = [int(t) for t in np.argsort(-imp)[:AT["top_k"]] if imp[t] > 0]
            m_tr = f_tr @ g + c0; ep = err_tr @ g
            gap = np.abs(g @ (ck["norm"]["mean"] + s * db) + c0 + contrib.sum(1) + ep - m_tr).max()
            assert gap < 1e-3 * (1 + np.abs(m_tr).max()), gap
            atr, ava = unit_auc(a_tr, ytr), unit_auc(a_va, yva)
            T = [{"target": target, "head": k, "value": val, "rank": r, "unit": t, "share": imp[t] / imp[imp > 0].sum(),
                  "fire_frac_train": fires[t], "flag_fires_gt_half": bool(fires[t] > AT["flag_fire_frac"]),
                  "val_auc_this_label": ava[t], "full_best_label": uf.loc[t].best_label, "full_val_auc": uf.loc[t].val_auc,
                  "malignant_auc_train": uf.loc[t].malignant_auc_train} for r, t in enumerate(top, 1)]
            tops += T
            real = ava[top].mean()
            ns = matched_null(np.array(top), fires, alive, rng, FX["n_null"]); null = ava[ns].mean(1)

            def ablate(u2):
                return lv[None] - np.einsum("nbk,vbk->bnv", a_va[:, u2], M[:, u2])

            def score(lg):
                p = softmax(lg.reshape(-1, lg.shape[-1])).reshape(lg.shape)[..., vi]
                return auc_matrix(rankdata(p.T, axis=0), yva[:, None])[0]
            auc0 = roc_auc_score(yva, softmax(lv)[:, vi])
            drop = auc0 - score(ablate(np.array(top)[None]))[0]
            nd = np.concatenate([auc0 - score(ablate(ns[i:i + 500])) for i in range(0, len(ns), 500)])
            cells.append({**base, "status": "ok", "top_units": " ".join(map(str, top)),
                          "n_top_fire_gt_half": sum(t["flag_fires_gt_half"] for t in T),
                          "n_top_same_item": sum(str(t["full_best_label"]).split("=")[0] == k for t in T),
                          "err_var_share_train": float(np.var(ep) / np.var(m_tr)), "top_mean_val_auc": real,
                          "null_p95": float(np.quantile(null, 0.95)), "p_auc": float((1 + (null >= real).sum()) / (1 + len(null))),
                          "head_val_auc_this_value": auc0, "ablation_drop_auc": drop, "null_drop_p95": float(np.quantile(nd, 0.95)),
                          "p_ablation": float((1 + (nd >= drop).sum()) / (1 + len(nd)))})
    return pd.DataFrame(cells), pd.DataFrame(tops), pd.DataFrame(hrows)


def run(seed):
    out = L["results"] / "attribution" / f"seed{seed}"
    if (out / "cells.csv").exists():
        print(f"attribution seed {seed}: done, skipping"); return
    lam = json.loads((L["results"] / "runs" / "chosen_lambda.json").read_text())["lam"]
    targets = {"study1_probe": (name_of("clf", None, seed), "probe"), "cbm_joint": (name_of("joint", lam, seed), "cbm"),
               "cbm_independent": (name_of("independent", None, seed), "cbm")}
    rng = np.random.default_rng(C.SEED)
    res = [analyse(t, b, s, rng) for t, (b, s) in targets.items()]
    cells, tops, hd = (pd.concat([r[i] for r in res]) for i in range(3))
    ok = cells.status == "ok"; thr = AT["alpha"] / FX["bonferroni_m"]
    for p in ("p_auc", "p_ablation"):
        cells[p + "_bonf_ok"] = np.where(ok, cells[p] <= thr, np.nan)
    cells["passes_both"] = np.where(ok, (cells.p_auc <= thr) & (cells.p_ablation <= thr), np.nan)
    pr = []
    for t, (b, s) in targets.items():
        f_tr, f_va, tr, va, kept, vocab, _ = load(b)
        ph = heads_probe(f_tr, tr, kept); ch = heads_cbm(b, kept) if s == "cbm" else None
        for k in kept:
            r = {"backbone": b, "head": k, "probe_val_bal_acc": balanced_accuracy_score(va[k + "_idx"], (f_va @ ph[k][0].T + ph[k][1]).argmax(1))}
            if ch:
                r["cbm_head_val_bal_acc"] = balanced_accuracy_score(va[k + "_idx"], (f_va @ ch[k][0].T + ch[k][1]).argmax(1))
            pr.append(r)
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "cells.csv", index=False); tops.to_csv(out / "top_units.csv", index=False)
    hd.to_csv(out / "head_accuracy.csv", index=False); pd.DataFrame(pr).to_csv(out / "probe_baseline.csv", index=False)
    print(f"attribution seed {seed}: {int(ok.sum())} cells tested, threshold 0.05/{FX['bonferroni_m']}, "
          f"pass both {int(np.nansum(cells.passes_both))}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True)
    run(ap.parse_args().seed)
