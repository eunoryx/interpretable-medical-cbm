"""LIDC concept-intervention test (POST HOC; rules = config.LIDC_INTERVENTION, written before running).
Saved joint CBMs (val-chosen lambda), seeds 0/1/2; VAL only; no training; test split never read.

    python -m lidc.intervention
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from lidc.table import analysis
from lidc.train import name_of

L, I = C.LIDC, C.LIDC_INTERVENTION
OUT = I["results"]


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def metrics(y, logits):
    p1 = softmax(logits)[:, 1]
    return balanced_accuracy_score(y, (p1 >= 0.5).astype(int)), roc_auc_score(y, p1)


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def run_seed(seed, lam, va, kept, vocab, rng):
    name = name_of("joint", lam, seed)
    ck = torch.load(L["ckpts"] / f"{name}.pt", map_location="cpu", weights_only=False)
    assert ck["mode"] == "joint" and ck["concepts"] == kept
    sd = {k: v.numpy().astype(np.float64) for k, v in ck["state_dict"].items()}
    z = np.load(L["feats"] / name / "val.npz")
    assert (z["case_id"] == va.case_id.to_numpy()).all()
    f = z["feats"].astype(np.float64)
    P = [softmax(f @ sd[f"heads.{j}.weight"].T + sd[f"heads.{j}.bias"]) for j in range(len(kept))]
    T = [np.eye(len(vocab[k]))[va[k + "_idx"].to_numpy()] for k in kept]
    W, b = sd["dx.weight"], sd["dx.bias"]
    dx = lambda blocks: np.concatenate(blocks, 1) @ W.T + b
    y = va.label.to_numpy()
    rows = []
    add = lambda cond, ba, auc, **kw: rows.append({"seed": seed, "condition": cond, "bal_acc": ba, "auc": auc, **kw})
    add("A_normal", *metrics(y, dx(P)))
    add("B_full_oracle", *metrics(y, dx(T)))
    for j, k in enumerate(kept):
        add(f"C_oracle_{k}", *metrics(y, dx([T[i] if i == j else P[i] for i in range(len(kept))])))
    Pc = np.concatenate(P, 1)
    sh = np.array([metrics(y, Pc[derangement(len(y), rng)] @ W.T + b) for _ in range(I["n_shuffles"])])
    add("D_shuffled", sh[:, 0].mean(), sh[:, 1].mean(), bal_acc_sd_over_shuffles=sh[:, 0].std(ddof=1),
        auc_sd_over_shuffles=sh[:, 1].std(ddof=1))
    saved = json.loads((L["results"] / "runs" / name / "result.json").read_text())
    rows[0].update(saved_result_bal_acc=saved["dx_bal_acc"], saved_result_auc=saved["dx_auc"])
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lam = json.loads((L["results"] / "runs" / "chosen_lambda.json").read_text())["lam"]
    missing = [name_of("joint", lam, s) for s in I["seeds"] if not (L["ckpts"] / f"{name_of('joint', lam, s)}.pt").exists()]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")
    lab, kept, vocab = analysis()
    va = lab[lab.split == I["split"]]
    rng = np.random.default_rng(I["shuffle_seed"])
    per = pd.DataFrame([r for s in I["seeds"] for r in run_seed(s, lam, va, kept, vocab, rng)])
    per.to_csv(OUT / "per_seed.csv", index=False)
    ref = json.loads((L["results"] / "runs" / "true_concept_reference.json").read_text())
    summ = per.groupby("condition", sort=False)[["bal_acc", "auc"]].agg(["mean", "std"])
    summ.columns = ["bal_acc_mean", "bal_acc_sd", "auc_mean", "auc_sd"]
    summ.to_csv(OUT / "summary.csv")
    json.dump({"lam": lam, "n_val": int(len(va)), "n_malignant_val": int(va.label.sum()), "concepts": kept,
               "true_concept_reference": ref}, open(OUT / "run_info.json", "w"), indent=2, default=float)
    print(summ.round(3).to_string()); print("ref", ref)
    print(per[per.condition == "A_normal"][["seed", "bal_acc", "auc", "saved_result_bal_acc", "saved_result_auc"]].round(4).to_string())


if __name__ == "__main__":
    main()
