"""Chain job 1: Derm7pt VAL re-score of saved checkpoints (config.DERM7PT_RESCORE). Test never read."""
import json
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
import config as C
from data import DermDataset, build_transform, make_loader
from models import load_cbm, load_classifier
from train_cbm import concept_index, fit_dx_on_concepts, onehot, train_val

R = C.DERM7PT_RESCORE; OUT = R["results"]


def m(y, prob):
    return {"bal_acc": balanced_accuracy_score(y, prob.argmax(1)), "acc": accuracy_score(y, prob.argmax(1)),
            "auc_macro_ovr": roc_auc_score(y, prob, multi_class="ovr", average="macro")}


@torch.no_grad()
def probs(model, loader, cbm):
    out = []
    for x, _, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(x.cuda())
        out.append((o[1] if cbm else o).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr, va = train_val(); y = va.label.to_numpy()
    loader = make_loader(DermDataset(va, build_transform(train=False)), 64, 0)
    rows = []
    for s in R["seeds"]:
        runs = {f"joint lam={l:g}": (C.CKPT_DIR / "cbm" / f"joint_lam{l:g}_seed{s}.pt", True) for l in R["lambdas"]}
        runs["classifier"] = (C.CKPT_DIR / R["classifier_ckpt"].format(seed=s), False)
        runs["independent"] = (C.CKPT_DIR / "cbm" / f"independent_seed{s}.pt", True)
        for name, (p, cbm) in runs.items():
            model = (load_cbm if cbm else load_classifier)(p, "cuda")
            rows.append({"model": name, "seed": s, **m(y, probs(model, loader, cbm))})
            del model; torch.cuda.empty_cache()
    _, _, lr = fit_dx_on_concepts(tr)
    pref = lr.predict_proba(onehot(concept_index(va)))
    rows.append({"model": "true concepts -> logreg", "seed": "deterministic", **m(y, pref)})
    df = pd.DataFrame(rows); df.to_csv(OUT / "per_seed.csv", index=False)
    g = df.groupby("model", sort=False)[["bal_acc", "acc", "auc_macro_ovr"]].agg(["mean", "std"])
    lines = ["# Derm7pt VAL re-score of saved checkpoints (POST HOC, chain job 1)", "",
             "No training. Test split not read. Mean ± sd over seeds 0, 1, 2. AUC = macro one-vs-rest over the 5 classes.",
             "", "| model | bal. acc. | accuracy | AUC (macro OvR) |", "|---|---|---|---|"]
    for k, r in g.iterrows():
        f = lambda c: f"{r[(c,'mean')]:.3f}" + ("" if np.isnan(r[(c,'std')]) else f" ± {r[(c,'std')]:.3f}")
        lines.append(f"| {k} | {f('bal_acc')} | {f('acc')} | {f('auc_macro_ovr')} |")
    old = pd.read_csv(C.RESULTS_DIR / "cbm" / "runs.csv")
    chk = []
    for r in old.itertuples():
        name = f"joint lam={r.lam:g}" if r.mode == "joint" else "independent"
        new = df[(df.model == name) & (df.seed == r.seed)].bal_acc.iloc[0]
        chk.append(abs(new - r.dx_bal_acc))
    clf = pd.read_csv(C.RESULTS_DIR / "classifier" / "final_seeds.csv")
    for r in clf.itertuples():
        chk.append(abs(df[(df.model == "classifier") & (df.seed == r.seed)].bal_acc.iloc[0] - r.val_bal_acc))
    lines += ["", f"Check: max |re-scored bal. acc. - saved bal. acc.| over all 15 checkpoints = {max(chk):.4f}.",
              "The reference logistic regression (lbfgs) is deterministic, so it is one value, not 3 seeds."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
