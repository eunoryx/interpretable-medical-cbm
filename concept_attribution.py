"""Study 2 check: which SAE units does each concept head rely on, and are they the units that
match its checklist item?

    python concept_attribution.py                  # all targets in config.ATTRIBUTION["targets"]
    python concept_attribution.py --targets cbm_joint

Method (see config.ATTRIBUTION): exact linear decomposition of each head's margin into SAE unit terms.
Top units per (head, value) are picked on TRAIN; label match, direct AUC, random-unit null and
ablation are scored on VAL. Study 1 uses post-hoc linear probes (a readout we add afterwards,
not part of the classifier). Reads train/val only; test is never opened.

Writes results/attribution/<target>/ (refuses to overwrite) and results/attribution/summary_*.csv.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from analyze_units import activations, auc_matrix, load_split, sae_source, valid
from backbones import get
from train_cbm import concept_index
from utils import fmt

AT = C.ATTRIBUTION
HEADS = list(C.CONCEPTS)
OUT = C.RESULTS_DIR / "attribution"


# ---------------------------------------------------------------- heads
def cbm_heads(bb):
    model = bb.load("cpu")
    return {h: (model.heads[j].weight.detach().numpy().astype(np.float64),
                model.heads[j].bias.detach().numpy().astype(np.float64)) for j, h in enumerate(HEADS)}


def probe_heads(f_tr, cidx_tr):
    """Post-hoc multinomial probes on clean TRAIN features (raw 512-d, like the CBM heads)."""
    heads = {}
    for j, h in enumerate(HEADS):
        lr = LogisticRegression(C=AT["probe_C"], max_iter=AT["probe_max_iter"])
        lr.fit(f_tr, cidx_tr[:, j])
        assert list(lr.classes_) == list(range(len(C.CONCEPTS[h]))), h
        W, b = lr.coef_, lr.intercept_
        if W.shape[0] == 1:          # binary head: sklearn stores one row; make it 2-class softmax form
            W, b = np.vstack([-W / 2, W / 2]), np.array([-b[0] / 2, b[0] / 2])
        heads[h] = (W.astype(np.float64), b.astype(np.float64))
    return heads


def margin_vec(W, b, v):
    others = [i for i in range(len(W)) if i != v]
    return W[v] - W[others].mean(0), b[v] - b[others].mean()


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ---------------------------------------------------------------- per-target analysis
def unit_auc(act, y):
    return auc_matrix(rankdata(act, axis=0), y[:, None].astype(np.int8))[0]


def matched_null(top, fire_frac, alive, rng, n):
    """n random sets of len(top) units; each slot drawn from the top unit's firing-rate bin."""
    cand = np.where(alive)[0]
    edges = np.quantile(fire_frac[cand], np.linspace(0, 1, AT["fire_bins"] + 1))
    bins = np.clip(np.searchsorted(edges, fire_frac, side="right") - 1, 0, AT["fire_bins"] - 1)
    cols = []
    for u in top:
        pool = cand[(bins[cand] == bins[u]) & ~np.isin(cand, top)]
        if len(pool) < 5:                           # bin too small: fall back to all other alive units
            pool = cand[~np.isin(cand, top)]
        cols.append(rng.choice(pool, n))
    return np.stack(cols, 1)


def analyse_target(name, rng):
    backbone, units_run, head_src = AT["targets"][name]
    bb = get(backbone)
    info = json.loads((C.RESULTS_DIR / "units" / units_run / "run_info.json").read_text())
    src = sae_source(info["sae_pool"], info["sae_d_hidden"], info["sae_l1"], bb)
    ck = torch.load(src, map_location="cpu", weights_only=False)

    f_tr, tr_df = load_split("train", bb)
    f_va, va_df = load_split("val", bb)
    cidx_tr = concept_index(tr_df)
    cidx_va = concept_index(va_df)
    a_tr, a_va = activations(ck, f_tr).astype(np.float64), activations(ck, f_va).astype(np.float64)
    s = np.asarray(ck["norm"]["scale"], dtype=np.float64)
    D = ck["state_dict"]["dec.weight"].numpy().astype(np.float64)          # 512 x d_hidden
    SD = s[:, None] * D                                                    # unit directions in raw feature space
    z_tr = (f_tr - ck["norm"]["mean"]) / ck["norm"]["scale"]
    dec = lambda a: (a @ D.T) + ck["state_dict"]["dec.bias"].numpy().astype(np.float64)
    err_tr = (z_tr - dec(a_tr)) * s                                        # SAE error term, raw space

    fires = (a_tr > 0).mean(0)
    alive = fires > 0
    units_full = pd.read_csv(C.RESULTS_DIR / "units" / units_run / "units_full.csv").set_index("unit")
    units_grp = pd.read_csv(C.RESULTS_DIR / "units" / units_run / "units_grouped.csv").set_index("unit")
    heads = probe_heads(f_tr, cidx_tr) if head_src == "probe" else cbm_heads(bb)

    cells, tops, head_rows = [], [], []
    for j, h in enumerate(HEADS):
        W, b = heads[h]
        logits_va = f_va @ W.T + b
        head_bal = balanced_accuracy_score(cidx_va[:, j], logits_va.argmax(1))
        head_rows.append({"target": name, "head": h, "head_kind": head_src,
                          "val_bal_acc": head_bal, "chance": 1 / len(W)})
        M = W @ SD                                                          # n_vals x d_hidden: unit -> logits
        group = "main" if h in AT["main_heads"] else "weak"
        for v, val in enumerate(C.CONCEPTS[h]):
            if val == C.ABSENT_VALUE:
                continue
            y_tr, y_va = (cidx_tr[:, j] == v).astype(np.int8), (cidx_va[:, j] == v).astype(np.int8)
            label = f"{h}={val}"
            base = {"target": name, "group": group, "head": h, "value": val, "label": label,
                    "train_pos": int(y_tr.sum()), "val_pos": int(y_va.sum()), "head_val_bal_acc": head_bal}
            if not (valid(y_tr) and valid(y_va)):
                cells.append({**base, "status": f"skipped (<{C.ANALYSIS['min_positives']} pos or neg)"})
                continue

            # --- attribution on TRAIN
            g, c0 = margin_vec(W, b, v)
            u = SD.T @ g                                                    # per unit: margin per unit of activation
            contrib = a_tr * u                                              # n x d_hidden, exact
            imp = contrib.mean(0)
            top = [int(t) for t in np.argsort(-imp)[:AT["top_k"]] if imp[t] > 0]
            m_tr = f_tr @ g + c0
            err_part = err_tr @ g
            const = g @ (ck["norm"]["mean"] + s * ck["state_dict"]["dec.bias"].numpy()) + c0
            gap = np.abs(const + contrib.sum(1) + err_part - m_tr).max()
            assert gap < 1e-3 * (1 + np.abs(m_tr).max()), f"decomposition not exact ({gap})"
            pos_mass = imp[imp > 0].sum()

            # --- match with the unit analysis (train-chosen best label, val AUC)
            auc_tr_all, auc_va_all = unit_auc(a_tr, y_tr), unit_auc(a_va, y_va)
            for r, t in enumerate(top, 1):
                fl, gl = units_full.loc[t], units_grp.loc[t]
                g_item = gl.best_label.split(":")[0].split("=")[0]
                tops.append({"target": name, "group": group, "head": h, "value": val, "rank": r, "unit": t,
                             "importance": imp[t], "share_of_pos_mass": imp[t] / pos_mass,
                             "fire_frac_train": fires[t], "flag_fires_gt_half": bool(fires[t] > AT["flag_fire_frac"]),
                             "train_auc_this_label": auc_tr_all[t], "val_auc_this_label": auc_va_all[t],
                             "full_best_label": fl.best_label, "full_val_auc": fl.val_auc,
                             "full_same_item": fl.best_label.split("=")[0] == h, "full_same_value": fl.best_label == label,
                             "full_holds_up": bool(fl.val_auc >= C.ANALYSIS["holds_up_auc"]),
                             "grouped_best_label": gl.best_label, "grouped_val_auc": gl.val_auc,
                             "grouped_same_item": g_item == h,
                             "grouped_holds_up": bool(gl.val_auc >= C.ANALYSIS["holds_up_auc"])})
            T = [t for t in tops if t["target"] == name and t["head"] == h and t["value"] == val]

            # --- direct val AUC vs best-train-AUC units and a firing-matched random null
            best5 = np.argsort(-np.where(alive, auc_tr_all, -np.inf))[:AT["top_k"]]
            real = auc_va_all[top].mean()
            null_sets = matched_null(np.array(top), fires, alive, rng, AT["n_null"])
            null = auc_va_all[null_sets].mean(1)
            rho = spearmanr(imp[alive], auc_tr_all[alive]).correlation

            # --- ablation on VAL: switch off the units, keep the SAE error term
            def ablate(units_2d):
                # units_2d: B x k -> head logits B x n x n_vals
                A = a_va[:, units_2d]                                       # n x B x k
                Mk = M[:, units_2d]                                         # n_vals x B x k
                return logits_va[None] - np.einsum("nbk,vbk->bnv", A, Mk)
            def scores(lg):
                p = softmax(lg.reshape(-1, lg.shape[-1])).reshape(lg.shape)[..., v]   # B x n
                return auc_matrix(rankdata(p.T, axis=0), y_va[:, None])[0]
            auc0 = roc_auc_score(y_va, softmax(logits_va)[:, v])
            lg_top = ablate(np.array(top)[None])
            drop_auc = auc0 - scores(lg_top)[0]
            drop_bal = head_bal - balanced_accuracy_score(cidx_va[:, j], lg_top[0].argmax(1))
            null_drop = np.concatenate([auc0 - scores(ablate(null_sets[i:i + 1000]))
                                        for i in range(0, len(null_sets), 1000)])

            cells.append({**base, "status": "ok", "top_units": " ".join(map(str, top)),
                          "n_top_fire_gt_half": sum(t["flag_fires_gt_half"] for t in T),
                          "n_top_full_same_item": sum(t["full_same_item"] for t in T),
                          "n_top_full_same_value": sum(t["full_same_value"] for t in T),
                          "n_top_full_same_value_holds_up": sum(t["full_same_value"] and t["full_holds_up"] for t in T),
                          "n_top_grouped_same_item": sum(t["grouped_same_item"] for t in T),
                          "top_share_of_pos_mass": sum(t["share_of_pos_mass"] for t in T),
                          "err_var_share_train": float(np.var(err_part) / np.var(m_tr)),
                          "top_mean_val_auc": real, "best_train_auc5_mean_val_auc": auc_va_all[best5].mean(),
                          "overlap_top_vs_best_train_auc5": len(set(top) & set(best5.tolist())),
                          "spearman_importance_vs_train_auc": rho,
                          "null_mean_val_auc_p95": float(np.quantile(null, 0.95)),
                          "p_auc": float((1 + (null >= real).sum()) / (1 + len(null))),
                          "head_val_auc_this_value": auc0, "ablation_drop_auc": drop_auc,
                          "ablation_drop_bal_acc": drop_bal,
                          "null_drop_auc_p95": float(np.quantile(null_drop, 0.95)),
                          "p_ablation": float((1 + (null_drop >= drop_auc).sum()) / (1 + len(null_drop)))})
    return pd.DataFrame(cells), pd.DataFrame(tops), pd.DataFrame(head_rows), {"sae_source": str(src), "backbone": bb.name}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["study1_probe", "cbm_joint", "cbm_independent"])
    ap.add_argument("--summary-tag", default="", help="summary files become summary_cells_<tag>.csv")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = f"_{a.summary_tag}" if a.summary_tag else ""
    for f in (f"summary_cells{sfx}.csv", f"summary_head_accuracy{sfx}.csv"):
        if (OUT / f).exists():
            raise FileExistsError(f"{OUT / f} exists; pass another --summary-tag")
    rng = np.random.default_rng(C.SEED)
    all_cells, all_tops, all_heads = [], [], []
    for name in a.targets:
        d = OUT / name
        if d.exists():
            raise FileExistsError(f"{d} exists (outputs are never overwritten)")
        print(f"##### {name}")
        cells, tops, heads, info = analyse_target(name, rng)
        d.mkdir(parents=True)
        cells.to_csv(d / "cells.csv", index=False)
        tops.to_csv(d / "top_units.csv", index=False)
        heads.to_csv(d / "head_accuracy.csv", index=False)
        (d / "run_info.json").write_text(json.dumps({**info, "target": name, "settings": AT,
                                                     "splits_read": ["train", "val"], "seed": C.SEED},
                                                    indent=2, default=str))
        if AT["targets"][name][2] == "probe":
            (d / "README.txt").write_text("STUDY 1 PROBES: the concept 'heads' here are post-hoc linear probes fitted on the\n"
                                          "frozen classifier's train features. They are a readout added afterwards and are\n"
                                          "not part of the classifier. Test set not read.\n")
        all_cells.append(cells); all_tops.append(tops); all_heads.append(heads)

    cells = pd.concat(all_cells); tops = pd.concat(all_tops); heads = pd.concat(all_heads)
    ok = cells[cells.status == "ok"].copy()
    m = AT["bonferroni_m"]       # one seed's family (Study 1 + joint + independent); fixed, see config
    for p in ("p_auc", "p_ablation"):
        ok[f"{p}_bonferroni_ok"] = ok[p] <= AT["alpha"] / m
    ok.to_csv(OUT / f"summary_cells{sfx}.csv", index=False)
    heads.to_csv(OUT / f"summary_head_accuracy{sfx}.csv", index=False)
    print(f"\ncells tested in this run: {len(ok)} (head/value with >= {C.ANALYSIS['min_positives']} pos and neg in train and val); "
          f"Bonferroni threshold per test = {AT['alpha']}/{m} = {AT['alpha'] / m:.5f} (family = one seed: Study 1 + joint + independent); "
          f"smallest attainable p = 1/(1+{AT['n_null']}) = {1 / (1 + AT['n_null']):.5f}")
    print("\nhead val balanced accuracy (study1_probe = post-hoc probe, a readout added afterwards):")
    print(fmt(heads.pivot(index="head", columns="target", values="val_bal_acc").reset_index()))
    cols = ["target", "head", "value", "val_pos", "top_units", "n_top_fire_gt_half", "n_top_full_same_item",
            "n_top_full_same_value_holds_up", "top_mean_val_auc", "best_train_auc5_mean_val_auc",
            "null_mean_val_auc_p95", "p_auc", "p_auc_bonferroni_ok", "ablation_drop_auc", "null_drop_auc_p95",
            "p_ablation", "p_ablation_bonferroni_ok", "err_var_share_train"]
    for grp in ("main", "weak"):
        print(f"\n##### {grp.upper()} heads" + (" (too weak to interpret)" if grp == "weak" else ""))
        print(fmt(ok[ok.group == grp][cols]))
    sk = cells[cells.status != "ok"]
    print(f"\nskipped cells: {len(sk)}: " + ", ".join(f"{r.target}:{r.label} (val {r.val_pos})" for r in sk.itertuples()))


if __name__ == "__main__":
    main()
