"""Chain job 5: why the plant SAE audit has low power (config.LIDC_POWER; added analysis, phase-1 untouched)."""
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from analyze_units import auc_matrix, valid
from concept_attribution import margin_vec, softmax, unit_auc
from lidc.plant import CK, FT, OUT as POUT, P, acts, load_cbm, matched_null_n, rname, table

W5 = C.LIDC_POWER
OUT = W5["results"]
THR = P["alpha"] / P["bonferroni_m"]


def eligible():
    out = []
    for lv in W5["levels"]:
        for s in P["cbm_seeds"]:
            r = json.loads((POUT / "runs" / rname(1, lv, s) / "result.json").read_text())
            out.append((lv, s, r["c_planted"], r["c_planted"] >= P["eligible_min_head_bal_acc"]))
    return pd.DataFrame(out, columns=["level", "cbm_seed", "head_P_bal_acc", "eligible"])


def reliance_k(ck, W, b, f_tr, f_va, ytr, yva, units, rng):
    a_tr, a_va = acts(ck, f_tr), acts(ck, f_va)
    s = np.asarray(ck["norm"]["scale"], dtype=np.float64)
    SD = s[:, None] * ck["state_dict"]["dec.weight"].numpy().astype(np.float64)
    fires = (a_tr > 0).mean(0); alive = fires > 0
    g, _ = margin_vec(W, b, 1)
    imp = (a_tr * (SD.T @ g)).mean(0)
    order = [int(t) for t in np.argsort(-imp) if imp[t] > 0]
    lv = f_va @ W.T + b; M = W @ SD
    ava = unit_auc(a_va, yva); auc0 = roc_auc_score(yva, softmax(lv)[:, 1])
    u = units.set_index("unit"); trk = (u.passes & (u.best_label == "planted=1"))
    rows = []
    for k in W5["ks"]:
        top = np.array(order[:k])
        if len(top) == 0:
            rows.append({"k": k, "n_top": 0, "tracks": False, "reliance": False}); continue
        ns = matched_null_n(top, fires, alive, rng, P["n_null"])
        real, null = ava[top].mean(), ava[ns].mean(1)

        def score(u2):
            lg = lv[None] - np.einsum("nbk,vbk->bnv", a_va[:, u2], M[:, u2])
            pp = softmax(lg.reshape(-1, lg.shape[-1])).reshape(lg.shape)[..., 1]
            return auc_matrix(rankdata(pp.T, axis=0), yva[:, None])[0]
        drop = auc0 - score(top[None])[0]
        nd = np.concatenate([auc0 - score(ns[i:i + 100]) for i in range(0, len(ns), 100)])
        p_auc = (1 + (null >= real).sum()) / (1 + len(null)); p_ab = (1 + (nd >= drop).sum()) / (1 + len(nd))
        rows.append({"k": k, "n_top": len(top), "tracks": bool(trk.loc[top].any()), "n_tracking_in_top": int(trk.loc[top].sum()),
                     "reliance": bool(p_auc <= THR and p_ab <= THR), "p_auc": p_auc, "p_ablation": p_ab,
                     "top_share": float(imp[top].sum() / imp[imp > 0].sum()), "ablation_drop_auc": drop})
    for r in rows:
        r["detected"] = r["tracks"] and r["reliance"]
        r["any_unit_tracks"] = bool(trk.any()); r["n_tracking_units"] = int(trk.sum())
        r["rank_first_tracking_unit"] = next((i + 1 for i, t in enumerate(order) if trk.loc[t]), None)
    return rows


def probe(W, b, f_tr, f_va, ptr, pva):
    lr = LogisticRegression(C=W5["probe_C"], max_iter=W5["probe_max_iter"]).fit(f_tr, ptr)
    u = lr.coef_[0] / np.linalg.norm(lr.coef_[0]); mu = f_tr.mean(0)

    def head(f):
        z = f @ W.T + b
        return balanced_accuracy_score(pva, z.argmax(1)), float(((2 * pva - 1) * (z[:, 1] - z[:, 0])).mean())
    ab = lambda d: f_va - ((f_va - mu) @ d)[:, None] * d[None]
    base = head(f_va); pr = head(ab(u))
    rng = np.random.default_rng(W5["dir_seed"])
    nulls = []
    for _ in range(W5["n_random_dirs"]):
        d = rng.standard_normal(f_va.shape[1]); d /= np.linalg.norm(d); nulls.append(head(ab(d)))
    nulls = np.array(nulls)
    return {"probe_val_bal_acc": balanced_accuracy_score(pva, lr.predict(f_va)), "headP_bal_acc": base[0], "headP_margin": base[1],
            "probe_drop_bal_acc": base[0] - pr[0], "probe_drop_margin": base[1] - pr[1],
            "null_drop_bal_acc_max": float((base[0] - nulls[:, 0]).max()), "null_drop_bal_acc_mean": float((base[0] - nulls[:, 0]).mean()),
            "null_drop_margin_max": float((base[1] - nulls[:, 1]).max()),
            "cos_headP_weight_vs_probe": float(abs(u @ (W[1] - W[0])) / np.linalg.norm(W[1] - W[0])),
            "probe_carries_P": bool(base[0] - pr[0] > (base[0] - nulls[:, 0]).max())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    el = eligible(); el.to_csv(OUT / "eligible.csv", index=False)
    lab, _, kept, vocab = table(1)
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    ptr, pva = tr.planted.to_numpy().astype(np.int8), va.planted.to_numpy().astype(np.int8)
    j = kept.index("planted")
    rows, prows = [], []
    for e in el[el.eligible].itertuples():
        name = rname(1, e.level, e.cbm_seed)
        f_tr, f_va = np.load(FT / name / "train.npz")["feats"].astype(np.float64), np.load(FT / name / "val.npz")["feats"].astype(np.float64)
        cbm, _ = load_cbm(name)
        W, b = cbm.heads[j].weight.detach().numpy().astype(np.float64), cbm.heads[j].bias.detach().numpy().astype(np.float64)
        prows.append({"level": e.level, "cbm_seed": e.cbm_seed, **probe(W, b, f_tr, f_va, ptr, pva)})
        for size in P["sae_sizes"]:
            for kind in ("trained", "random"):
                for ss in P["sae_seeds"]:
                    ck = torch.load(CK / "sae" / name / f"{kind}_d{size}_s{ss}.pt", map_location="cpu", weights_only=False)
                    units = pd.read_csv(POUT / "audit" / name / f"{kind}_d{size}_s{ss}" / "units.csv")
                    rng = np.random.default_rng(C.SEED)
                    for r in reliance_k(ck, W, b, f_tr, f_va, ptr, pva, units, rng):
                        rows.append({"level": e.level, "cbm_seed": e.cbm_seed, "size": size, "kind": kind, "sae_seed": ss, **r})
                print(name, size, kind, "done", flush=True)
    A = pd.DataFrame(rows); A.to_csv(OUT / "per_audit.csv", index=False)
    Pr = pd.DataFrame(prows); Pr.to_csv(OUT / "probe.csv", index=False)
    rates = A.groupby(["size", "kind", "k"]).agg(audits=("tracks", "size"), any_unit_tracks=("any_unit_tracks", "mean"),
                                                 tracks=("tracks", "mean"), reliance=("reliance", "mean"),
                                                 detected=("detected", "mean"), top_share=("top_share", "mean")).reset_index()
    rates.to_csv(OUT / "rates.csv", index=False)
    # ---------------- verdict (rule in config, first match wins)
    carries = Pr.probe_carries_P.mean() > 0.5
    verdicts = {}
    for (size, kind), g in rates.groupby(["size", "kind"]):
        g = g.set_index("k")
        if not carries:
            v = "P is not carried by one linear direction (probe ablation not beyond the random-direction null)"
        elif g.loc[5, "detected"] < W5["det_target"] and (g.loc[[k for k in W5["ks"] if k > 5], "detected"] >= W5["det_target"]).any():
            v = "the TEST: top-5 is too few units (detection reaches 0.80 with more units)"
        elif g.loc[50, "tracks"] < W5["track_min"]:
            v = "the SAE: its units do not track P (even among the top 50)"
        elif ((g.tracks >= W5["track_min"]) & (g.reliance < W5["rel_min"])).any():
            v = "the SAE/attribution: units track P but the reliance test fails"
        else:
            v = "mixed"
        verdicts[f"{size} units, {kind}"] = v
    tab = lambda df: "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" + "".join(
        "| " + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r) + " |\n" for r in df.itertuples(index=False))
    pr_show = Pr[["level", "cbm_seed", "headP_bal_acc", "probe_val_bal_acc", "probe_drop_bal_acc", "null_drop_bal_acc_max",
                  "probe_drop_margin", "null_drop_margin_max", "cos_headP_weight_vs_probe", "probe_carries_P"]]
    txt = ["# Why the planted-signal SAE audit has low power (ADDED ANALYSIS, post hoc; chain job 5)", "",
           "**Scope.** Phase-1 rules and results are unchanged. Plan and verdict rule are in `config.LIDC_POWER`, written before running. Train/val only; test not read.",
           f"Eligible CBMs (head P >= 0.90): " + ", ".join(f"a={r.level:g} seed {r.cbm_seed} ({r.head_P_bal_acc:.3f})" for r in el[el.eligible].itertuples())
           + f". That gives {len(el[el.eligible])} CBMs × 3 SAE seeds = {3 * len(el[el.eligible])} audits per SAE size and kind.", "",
           "**Definitions.**",
           "- \"tracks\": at least one of the top-k units passes the phase-1 unit test with best label planted=1.",
           "- \"reliance\": both firing-matched null tests pass at 0.05/39.",
           "- \"detected\": tracks AND reliance.",
           "- \"any unit tracks\": at least one unit anywhere in the dictionary tracks P.", "",
           "## a + b) Tracking vs reliance, by k", "", tab(rates), "",
           "## c) Linear probe without an SAE (val)", "",
           "Each row ablates the probe's direction from the val features. The null ablates 50 random directions; \"null max\" is the largest null drop.", "",
           tab(pr_show), "",
           "## d) Verdict (rule in config, first matching line wins)", ""]
    txt += [f"- {k}: **{v}**" for k, v in verdicts.items()]
    # median rank of the first tracking unit (trained)
    rk = A[(A.k == 5)].groupby(["size", "kind"]).rank_first_tracking_unit.median()
    txt += ["", "**Where the first P-tracking unit ranks in margin importance** (median over audits, NaN = none tracks):", ""]
    txt += [f"- {s} units, {k}: {v}" for (s, k), v in rk.items()]
    (OUT / "report.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
