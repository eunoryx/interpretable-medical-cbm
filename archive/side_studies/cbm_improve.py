"""Study 2: three cheap changes to the joint CBM (lambda 0.1) concept heads, one at a time. Val only.

    python cbm_improve.py            # train missing runs (restartable), then the table
    python cbm_improve.py --tables   # table only

Variants and the seed-noise rule are in config.CBM_IMPROVE / config.CONCEPT_MERGE. Baseline = the existing
Study 2 runs results/cbm/runs/joint_lam0.1_seed*. The test split is never read. No SAE / attribution.

For the three merged heads, every run (baseline included) is also scored as absent/present on val
(prediction = any non-absent value), so the merged variant can be compared like for like.
Writes results/cbm/improve/{runs_long.csv, comparison_val.csv}.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

import config as C
from data import DermDataset, build_transform, make_loader
from models import load_cbm
from train_cbm import CKPT, HEADS, OUT, concept_index, concept_lut, predict, run_name, train_one, train_val

IM = C.CBM_IMPROVE
DIR = OUT / "improve"
MERGED = list(C.CONCEPT_MERGE)


def ckpt_of(variant, seed):
    name = run_name("joint", IM["lam"], seed)
    if variant == "baseline":
        return OUT / "runs" / name / "result.json", CKPT / f"{name}.pt"
    return DIR / variant / "runs" / name / "result.json", CKPT / "improve" / variant / f"{name}.pt"


@torch.no_grad()
def binary_scores(ckpt_path):
    """Val balanced accuracy of the 3 merge heads as absent/present (index 0 = absent in both vocabularies)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = load_cbm(ckpt_path, device)
    _, va = train_val()
    for h in HEADS:
        assert ck["concepts"][h][0] == C.ABSENT_VALUE
    loader = make_loader(DermDataset(va, build_transform(train=False, size=ck.get("img_size", C.IMG_SIZE),
                                                         geometry=ck.get("geometry", "squash"))),
                         C.CBM["train"]["batch_size"], C.CBM["train"]["num_workers"])
    lut = concept_lut([va], device, ck.get("merge"))
    _, _, cy, cp, _ = predict(model, loader, device, C.CBM["train"]["amp"] and device == "cuda", lut)
    truth = concept_index(va)                                  # full vocabulary, absent = 0
    return {f"bin_{h}": balanced_accuracy_score(truth[:, HEADS.index(h)] > 0, cp[:, HEADS.index(h)] > 0)
            for h in MERGED}


def collect():
    rows = []
    for variant in ["baseline"] + list(IM["variants"]):
        for seed in IM["seeds"]:
            res_p, ck_p = ckpt_of(variant, seed)
            if not (res_p.exists() and ck_p.exists()):
                continue
            r = json.loads(res_p.read_text())
            row = {"variant": variant, "seed": seed, "epoch": r["epoch"], "dx_bal_acc": r["dx_bal_acc"],
                   "concept_bal_acc_mean": r["concept_bal_acc_mean"],
                   **{f"c_{h}": r[f"c_{h}"] for h in HEADS}, **binary_scores(ck_p)}
            if r.get("merged"):                                # merged heads: full-vocab score does not exist
                for h in MERGED:
                    assert abs(row[f"c_{h}"] - row[f"bin_{h}"]) < 1e-9, h
                    row[f"c_{h}"] = np.nan
                row["concept_bal_acc_mean"] = np.nan          # mixes binary heads: not comparable
            rows.append(row)
    return pd.DataFrame(rows)


def table(long):
    k = IM["noise_k"]
    metrics = (["dx_bal_acc"] + [f"c_{h}" for h in HEADS] + [f"bin_{h}" for h in MERGED]
               + ["concept_bal_acc_mean", "epoch"])
    base = long[long.variant == "baseline"]
    out = []
    for m in metrics:
        b = base[m]
        row = {"metric": m, "baseline": f"{b.mean():.3f} ± {b.std():.3f}"}
        for v in IM["variants"]:
            d = long[long.variant == v][m].dropna()
            if len(d) == 0:
                row[v] = "n/a"
                continue
            delta = d.mean() - b.mean()
            se = np.sqrt(d.var() / len(d) + b.var() / len(b))
            beyond = abs(delta) > k * se and m != "epoch"
            apart = d.min() > b.max() or d.max() < b.min()
            row[v] = (f"{d.mean():.3f} ± {d.std():.3f} ({delta:+.3f})"
                      + (" *" if beyond else "") + (" †" if apart else ""))
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--variants", nargs="*", default=list(IM["variants"]))
    a = ap.parse_args()
    if not a.tables:
        for v in a.variants:
            for seed in IM["seeds"]:
                train_one("joint", IM["lam"], seed, variant=v)
    DIR.mkdir(parents=True, exist_ok=True)
    long = collect()
    long.to_csv(DIR / "runs_long.csv", index=False)
    t = table(long)
    t.to_csv(DIR / "comparison_val.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n##### joint CBM lambda={IM['lam']}, VAL, mean ± std over seeds {IM['seeds']} (delta vs baseline); test not read")
    print(f"* = |delta| > {IM['noise_k']} x sqrt(sd_v^2/n + sd_b^2/n);  † = 3-seed ranges do not overlap")
    print("c_* = full value set; bin_* = scored as absent/present (all runs); n/a = head merged in that variant")
    print(t.to_string(index=False))
    print("\nruns per variant:", long.groupby("variant").seed.count().to_dict())


if __name__ == "__main__":
    main()
