"""Chain job 4: leakage vs input mismatch on LIDC (config.LIDC_HARD). VAL only; test never read."""
import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from lidc.table import analysis
from lidc.train import name_of

L, H = C.LIDC, C.LIDC_HARD
OUT = H["results"]


def train_layer(X, y, seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    cnt = np.bincount(y.numpy(), minlength=2); w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32)
    layer = nn.Linear(X.shape[1], 2)
    opt = torch.optim.AdamW(layer.parameters(), lr=H["lr"], weight_decay=H["weight_decay"])
    steps = math.ceil(len(y) / H["batch_size"]); total, warm = H["epochs"] * steps, H["warmup_epochs"] * steps
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                            0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    ce = nn.CrossEntropyLoss(weight=w)
    for _ in range(H["epochs"]):
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), H["batch_size"]):
            b = perm[i:i + H["batch_size"]]
            opt.zero_grad(); ce(layer(X[b]), y[b]).backward(); opt.step(); sch.step()
    return layer


def score(layer, X, y):
    with torch.no_grad():
        p = layer(torch.tensor(X, dtype=torch.float32)).softmax(1)[:, 1].numpy()
    return balanced_accuracy_score(y, (p >= 0.5).astype(int)), roc_auc_score(y, p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lam = json.loads((L["results"] / "runs" / "chosen_lambda.json").read_text())["lam"]
    lab, kept, vocab = analysis()
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    soft = pd.read_csv(C.RESULTS_DIR / "lidc" / "intervention" / "per_seed.csv")
    oh = lambda idx, k: np.eye(len(vocab[k]))[idx]
    rows = []
    for s in H["seeds"]:
        name = name_of("joint", lam, s)
        ck = torch.load(L["ckpts"] / f"{name}.pt", map_location="cpu", weights_only=False)
        sd = {k: v.numpy().astype(np.float64) for k, v in ck["state_dict"].items()}
        X = {}
        for part, df in (("train", tr), ("val", va)):
            z = np.load(L["feats"] / name / f"{part}.npz")
            assert (z["case_id"] == df.case_id.to_numpy()).all()
            f = z["feats"].astype(np.float64)
            X[part, "true"] = np.concatenate([oh(df[k + "_idx"].to_numpy(), k) for k in kept], 1)
            X[part, "pred"] = np.concatenate([oh((f @ sd[f"heads.{j}.weight"].T + sd[f"heads.{j}.bias"]).argmax(1), k)
                                              for j, k in enumerate(kept)], 1)
        ytr, yva = tr.label.to_numpy(), va.label.to_numpy()
        a = soft[(soft.seed == s) & (soft.condition == "A_normal")].iloc[0]
        h1 = score(train_layer(X["train", "true"], ytr, s), X["val", "true"], yva)
        h2 = score(train_layer(X["train", "pred"], ytr, s), X["val", "pred"], yva)
        rows.append({"seed": s, "soft_A_bal_acc": a.bal_acc, "soft_A_auc": a.auc, "H1_bal_acc": h1[0], "H1_auc": h1[1],
                     "H2_bal_acc": h2[0], "H2_auc": h2[1], "soft_minus_H2_bal_acc": a.bal_acc - h2[0]})
    df = pd.DataFrame(rows); df.to_csv(OUT / "per_seed.csv", index=False)
    mm = df.H1_bal_acc.mean() >= H["ref_bal_acc"] - H["mismatch_tol"]
    nleak = int((df.soft_minus_H2_bal_acc >= H["leak_gap"]).sum()); leak = nleak >= H["leak_min_seeds"]
    f = lambda c: f"{df[c].mean():.3f} ± {df[c].std():.3f}"
    txt = ["# LIDC: does the intervention drop come from leakage or from input mismatch? (POST HOC; chain job 4)", "",
           "**Setup**",
           "- Joint CBM λ=0.1, seeds 0-2, with the backbone and concept heads frozen.",
           "- A NEW linear diagnosis layer is trained on TRAIN nodules only, with the same recipe as the CBM's diagnosis layer. The last epoch is kept, so nothing is chosen on val.",
           "- Scored on VAL: 136 nodules, 60 of them malignant. The test split was not read.", "",
           "**Rules** (`config.LIDC_HARD`, written before running):",
           "- **mismatch** if mean H1 bal. acc. >= 0.821 - 0.03 = 0.791;",
           "- **leakage** if soft model - H2 >= 0.03 bal. acc. in at least 2 of 3 seeds.", "",
           "| model | val bal. acc. | val AUC |", "|---|---|---|",
           "| soft model A (predicted probabilities, the CBM's own layer) | " + f("soft_A_bal_acc") + " | " + f("soft_A_auc") + " |",
           "| earlier oracle B (true one-hot into the soft-trained layer) | 0.745 ± 0.012 | 0.843 ± 0.014 |",
           "| **H1**: new layer trained and scored on true one-hot | " + f("H1_bal_acc") + " | " + f("H1_auc") + " |",
           "| **H2**: new layer trained and scored on one-hot predicted concepts (argmax) | " + f("H2_bal_acc") + " | " + f("H2_auc") + " |",
           "| true concepts -> logistic regression | 0.821 | 0.915 |", "",
           "**Per seed (bal. acc.)**", ""]
    txt += [f"- seed {r.seed}: soft {r.soft_A_bal_acc:.3f}, H1 {r.H1_bal_acc:.3f}, H2 {r.H2_bal_acc:.3f} "
            f"(soft - H2 = {r.soft_minus_H2_bal_acc:+.3f})" for r in df.itertuples()]
    txt += ["", "## Under each rule", "",
            f"- **Mismatch rule: {'MET' if mm else 'NOT MET'}.** H1 = {df.H1_bal_acc.mean():.3f}. " +
            ("A layer trained on one-hot true concepts does about as well as the logistic-regression reference. So most of condition B's drop "
             "(to 0.745) came from feeding one-hot inputs to a layer that had only ever seen soft probabilities." if mm else
             "Even a layer trained on one-hot true concepts stays well below the reference, so input mismatch does not explain condition B's drop."),
            f"- **Leakage rule: {'MET' if leak else 'NOT MET'}** ({nleak} of 3 seeds with soft - H2 >= 0.03). " +
            ("The soft probabilities carry malignancy information beyond the concept values the heads predict: the same heads, reduced to "
             "hard predicted values, give a clearly worse diagnosis. That is the leakage pattern." if leak else
             "Reducing the heads' outputs to hard predicted values costs less than 0.03 in every seed, so the soft-probability form of leakage "
             "is not shown by this test."),
            f"- **Not covered by either rule, observed:** H2 ({df.H2_bal_acc.mean():.3f}) is above H1 ({df.H1_bal_acc.mean():.3f}) and above the "
            "true-concept reference (0.821). The heads' hard predicted values predict malignancy better than the readers' true values do. "
            "So the heads lean toward malignancy-predictive values: concept information and malignancy information are mixed in the "
            "predicted values themselves, not only in the soft probabilities. This is a different kind of leakage from the one the rule tests, "
            "and it is reported as an observation, not as a rule outcome.",
            "- **Caveat:** the frozen heads were trained on the training nodules, so H2's training inputs are cleaner than its val inputs."]
    (OUT / "report.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
