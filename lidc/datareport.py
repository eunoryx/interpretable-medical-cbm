"""LIDC data report (Step 2; no model training). CPU only.

    python -m lidc.datareport

Analysis set = included nodules (>= 3 readers, >= 3 mm) that have a crop and a malignancy label (mean != 3).
Grouping rule (decision 2) is applied on TRAIN + VAL counts only and written to results/lidc/data/grouping.json.
"""
import hashlib
import itertools
import json
import shutil

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from torchvision.models import ResNet18_Weights, resnet18

import config as C

L = C.LIDC
DATA = L["results"] / "data"
CON = L["concepts_final"]


def grouping(df):
    tv = df[df.split.isin(["train", "val"])]
    maps, log = {}, []
    for k in CON:
        vals = sorted(df[k].unique())
        m = {v: v for v in vals}
        while True:
            g = tv[k].map(m)
            cur = sorted(set(m.values()))
            cnt = {s: {v: int((g[tv.split == s] == v).sum()) for v in cur} for s in ("train", "val")}
            small = [v for v in cur if min(cnt["train"][v], cnt["val"][v]) < L["group_min"]]
            if not small or len(cur) == 1:
                break
            v = min(small, key=lambda x: (min(cnt["train"][x], cnt["val"][x]), x))
            i = cur.index(v)
            nb = [cur[j] for j in (i - 1, i + 1) if 0 <= j < len(cur)]
            tgt = sorted(nb, key=lambda x: (-cnt["train"][x], x))[0]          # more train nodules; ties -> lower
            log.append(f"{k}: value {v} (train {cnt['train'][v]}, val {cnt['val'][v]}) -> {tgt}")
            m = {a: (tgt if b == v else b) for a, b in m.items()}
        maps[k] = {int(a): int(b) for a, b in m.items()}
        if len(set(m.values())) == 1:
            log.append(f"{k}: DROPPED (one value left)")
    return maps, log


def kripp_alpha(units, metric):
    """units: list of rating lists (variable length >= 2). metric: 'nominal' or 'interval'."""
    vals = [v for u in units for v in u]
    pairs_o, n = [], 0
    for u in units:
        m = len(u)
        if m < 2:
            continue
        for a, b in itertools.permutations(u, 2):
            pairs_o.append(((a - b) ** 2 if metric == "interval" else float(a != b)) / (m - 1))
        n += m
    Do = sum(pairs_o) / n
    allv = np.array(vals, dtype=float)
    if metric == "interval":
        De = ((allv[:, None] - allv[None, :]) ** 2).sum() / (len(allv) * (len(allv) - 1))
    else:
        De = (allv[:, None] != allv[None, :]).sum() / (len(allv) * (len(allv) - 1))
    return 1 - Do / De


def pairwise_agreement(units):
    a = [float(x == y) for u in units for x, y in itertools.combinations(u, 2)]
    return float(np.mean(a))


@torch.no_grad()
def feats(paths):
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    mean = torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1); std = torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(paths), 64):
        x = torch.tensor(np.stack([np.load(p).astype(np.float32) for p in paths[i:i + 64]]))
        out.append(net((x - mean) / std))
    f = torch.cat(out).numpy()
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def main():
    nod = pd.read_csv(DATA / "nodules.csv")
    meta = pd.read_csv(DATA / "crops_meta.csv").drop_duplicates(["patient_id", "series_uid", "nodule"], keep="last")
    split = json.load(open(DATA / "split_all.json"))
    failed = json.load(open(DATA / "cluster_failed_new.json"))
    done = {json.loads(l)["patient"] for l in open(DATA / "stream_done.jsonl")}
    m = nod.merge(meta.drop(columns=["split", "included", "centroid_z_mm"]), on=["patient_id", "series_uid", "nodule"], how="inner")
    inc = m[m.included]
    lab = inc[inc.malignancy.notna()].copy()
    lab["malignancy"] = lab.malignancy.astype(int)
    R = {}

    sp = pd.Series({p: s for p, s in split.items() if p in done}).value_counts()
    print("patients downloaded per split:", sp.to_dict(), "| pending (clustering failed):", len(failed))
    print("nodules (all clusters cropped) per split:", m.split.value_counts().to_dict())
    print("included nodules per split:", inc.split.value_counts().to_dict())
    t = pd.crosstab(lab.malignancy.map({0: "benign", 1: "malignant"}), lab.split)[["train", "val", "test"]]
    print("\nlabelled (included, mean malignancy != 3):\n" + t.to_string())

    maps, log = grouping(lab)
    json.dump({"maps": maps, "log": log}, open(DATA / "grouping.json", "w"), indent=1)
    print("\ngrouping rule (train+val counts):", "\n  " + "\n  ".join(log) if log else "nothing triggered")
    for k in CON:
        lab[f"{k}_g"] = lab[k].map(maps[k])
    kept = [k for k in CON if lab[f"{k}_g"].nunique() > 1]
    print("\nper-concept counts after grouping (value: train / val / test; * = < 10 in train or val):")
    for k in CON:
        tt = pd.crosstab(lab[f"{k}_g"], lab.split).reindex(columns=["train", "val", "test"], fill_value=0)
        print(f"  {k}{'' if k in kept else ' [DROPPED]'}: " + ", ".join(
            f"{v}: {r.train}/{r.val}/{r.test}{'*' if min(r.train, r.val) < 10 else ''}" for v, r in tt.iterrows()))

    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    print("\nconcept vs malignancy (train): Spearman rho, and malignant fraction per grouped value")
    for k in CON:
        rho = spearmanr(tr[k], tr.malignancy).correlation
        frac = tr.groupby(f"{k}_g").malignancy.mean().round(2).to_dict()
        print(f"  {k:12s} rho {rho:+.3f} | {frac}")
    X = lambda d: pd.get_dummies(d[[f"{k}_g" for k in kept]].astype(str)).reindex(
        columns=pd.get_dummies(tr[[f"{k}_g" for k in kept]].astype(str)).columns, fill_value=0).values.astype(float)
    if kept:
        lr = LogisticRegression(C=C.CBM["indep_C"], class_weight="balanced", max_iter=5000).fit(X(tr), tr.malignancy)
        ba = balanced_accuracy_score(va.malignancy, lr.predict(X(va)))
    else:
        ba = float("nan")                                   # no concept survived: gate (b) will fail
    print(f"\nTRUE concepts -> malignancy, logistic regression (train -> val): balanced accuracy {ba:.3f} "
          f"(concepts used: {kept})")

    tv = inc[inc.split.isin(["train", "val"])]
    print(f"\ninter-radiologist agreement (train+val included nodules, n={len(tv)}):")
    rows = []
    for k in L["ordinal_concepts"] + ["calcification", "malignancy"]:
        units = [json.loads(s) for s in tv[f"{k}_ratings"]]
        if k == "calcification":
            units = [[int(v != 6) for v in u] for u in units]
        rows.append({"concept": k, "mean_pairwise_exact": pairwise_agreement(units),
                     "kripp_alpha": kripp_alpha(units, "nominal" if k == "calcification" else "interval"),
                     "alpha_metric": "nominal" if k == "calcification" else "interval"})
    ag = pd.DataFrame(rows); ag.to_csv(DATA / "agreement_trainval.csv", index=False)
    print(ag.round(3).to_string(index=False))

    print("\nscanner / slice thickness, benign vs malignant (train):")
    print(pd.crosstab(tr.manufacturer, tr.malignancy.map({0: "benign", 1: "malignant"})).to_string())
    tr_ = tr.assign(thk=pd.cut(tr.slice_thickness_dcm, [0, 1.0, 1.5, 2.0, 2.5, 5.1], labels=["<=1", "1-1.5", "1.5-2", "2-2.5", ">2.5"]))
    print(pd.crosstab(tr_.thk, tr_.malignancy.map({0: "benign", 1: "malignant"})).to_string())
    print("slice flag (side slice = centre or > 1 mm from target):", lab.groupby("split").slice_flag.mean().round(3).to_dict(),
          "| benign/malignant (train):", tr.groupby("malignancy").slice_flag.mean().round(3).to_dict())

    paths = [L["crops"] / f for f in m.file]
    md5 = [hashlib.md5(np.load(p).tobytes()).hexdigest() for p in paths]
    m = m.assign(md5=md5)
    dup = m.groupby("md5").filter(lambda g: g.split.nunique() > 1)
    print(f"\nexact duplicates (MD5 of crops) across splits: {dup.md5.nunique()} groups; within any split: "
          f"{int(m.md5.duplicated().sum())} duplicate crops")
    F = feats(paths)
    idx = {s: np.where(m.split.to_numpy() == s)[0] for s in ("train", "val", "test")}
    S = F[idx["train"]] @ F[idx["train"]].T; np.fill_diagonal(S, -1); ref = S.max(1)
    print(f"cosine reference, within-train nearest neighbour: median {np.median(ref):.3f}, p99 {np.percentile(ref, 99):.3f}, "
          f"n>=0.95 {(ref >= 0.95).sum()}, n>=0.98 {(ref >= 0.98).sum()} of {len(ref)}")
    near = []
    for a, b in (("val", "train"), ("test", "train"), ("test", "val")):
        S = F[idx[a]] @ F[idx[b]].T
        mx, arg = S.max(1), S.argmax(1)
        print(f"  {a} -> nearest {b}: median {np.median(mx):.3f}, p99 {np.percentile(mx, 99):.3f}, max {mx.max():.4f}, "
              f"n>=0.95 {(mx >= 0.95).sum()}, n>=0.98 {(mx >= 0.98).sum()}")
        for i in np.argsort(-mx)[:10]:
            near.append({"a": m.file.iloc[idx[a][i]], "b": m.file.iloc[idx[b][arg[i]]], "cos": float(mx[i])})
    pd.DataFrame(near).sort_values("cos", ascending=False).to_csv(DATA / "near_duplicates_top.csv", index=False)
    print("\nfree space log:\n" + open(DATA / "stream_free_space.csv").read())
    top = DATA / "c_top_folders.txt"
    print("10 largest top-level folders on C: (MB, sizes only):\n"
          + ("".join(open(top).readlines()[:10]) if top.exists() and top.stat().st_size else "(measurement not finished)"))
    trva = m[m.split.isin(["train", "val"])]
    tv_dup = int(trva.groupby("md5").split.nunique().gt(1).sum())
    te_md5 = set(m[m.split == "test"].md5)
    te_dup_md5 = set(m[m.split.isin(["train", "val"]) & m.md5.isin(te_md5)].md5)
    json.dump({"labelled_train": int((lab.split == "train").sum()),
               "malignant_val": int(((lab.split == "val") & (lab.malignancy == 1)).sum()),
               "concepts_surviving": kept, "n_concepts_surviving": len(kept),
               "free_gb_c": shutil.disk_usage(__file__).free / 1e9,
               "train_val_exact_dup_groups": tv_dup,
               "test_crops_duplicated_in_trainval": sorted(m[(m.split == "test") & m.md5.isin(te_dup_md5)].file)},
              open(DATA / "gates_input.json", "w"), indent=1)


if __name__ == "__main__":
    main()
