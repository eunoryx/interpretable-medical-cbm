"""LIDC-IDRI metadata (no images): label-free subset, nodule inclusion, concept medians, patient split,
grouping-rule check, counts. Rules in config.LIDC.

    python -m lidc.meta
"""
import json
import math

import numpy as np
import pandas as pd

import config as C
from lidc._compat import pl

L = C.LIDC
OUT = L["results"] / "data"


def round_half_up(x):
    return int(math.floor(x + 0.5))


def subset():
    s = pd.DataFrame(json.load(open(OUT / "tcia_ct_series.json")))
    per = s.groupby("PatientID").FileSize.sum().sort_index()
    order = np.random.default_rng(L["subset_seed"]).permutation(per.index.to_numpy())
    keep, tot = [], 0
    for p in order:
        if tot + per[p] > L["subset_max_bytes"]:
            break
        keep.append(p); tot += int(per[p])
    return keep, tot, s[s.PatientID.isin(keep)]


def split_of(patients):
    ps = np.array(sorted(patients))
    perm = np.random.default_rng(L["split_seed"]).permutation(ps)
    n = len(perm); a = int(round(L["split_frac"][0] * n)); b = a + int(round(L["split_frac"][1] * n))
    return {p: ("train" if i < a else "val" if i < b else "test") for i, p in enumerate(perm)}


def nodules(patients, split):
    rows, ratings = [], []
    for scan in pl.query(pl.Scan).filter(pl.Scan.patient_id.in_(patients)).all():
        try:
            clusters = scan.cluster_annotations(verbose=False)
        except Exception as e:                                   # pylidc ClusterError etc.
            print(f"{scan.patient_id}: clustering failed ({e})"); continue
        zs = np.asarray(scan.slice_zvals, dtype=float)
        for ni, anns in enumerate(clusters):
            diam = float(np.mean([a.diameter for a in anns]))
            cents = np.array([a.centroid for a in anns], dtype=float)          # (i=row, j=col, k=slice idx)
            ci, cj, ck = cents.mean(0)
            z = float(np.interp(ck, np.arange(len(zs)), zs))
            r = {"patient_id": scan.patient_id, "series_uid": scan.series_instance_uid, "nodule": ni,
                 "n_readers": len(anns), "diameter_mm": diam, "centroid_row": ci, "centroid_col": cj,
                 "centroid_z_mm": z, "pixel_spacing": scan.pixel_spacing, "slice_thickness": scan.slice_thickness,
                 "split": split[scan.patient_id],
                 "included": len(anns) >= L["min_readers"] and diam >= L["min_diameter_mm"]}
            for k in L["concepts"] + ["malignancy"]:
                v = [getattr(a, k) for a in anns]
                r[f"{k}_median"] = float(np.median(v))
                ratings.append({"patient_id": scan.patient_id, "nodule": ni, "concept": k, "ratings": v})
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(ratings)


def malignancy_label(med, mode):
    if mode == "round_half_up":
        m = round_half_up(med)
        return None if m == 3 else int(m >= 4)
    if mode == "drop_halves":
        if med != int(med) or med == 3:
            return None
        return int(med >= 4)
    raise ValueError(mode)


def grouping(df):
    """Apply the merge rule on train+val counts; returns {concept: {raw value -> grouped value}} and a log."""
    tv = df[df.split.isin(["train", "val"])]
    maps, log = {}, []
    for k in L["concepts"]:
        vals = sorted(df[k].unique())
        m = {v: v for v in vals}
        while True:
            g = tv[k].map(m)
            cur = sorted(set(m.values()))
            small = [v for v in cur if min((g[tv.split == s] == v).sum() for s in ("train", "val")) < L["group_min"]]
            if not small or len(cur) == 1:
                break
            v = small[0]
            tgt = max([c for c in cur if c < v], default=None)
            if tgt is None:
                tgt = min(c for c in cur if c > v)
            log.append(f"{k}: value {v} -> {tgt}")
            m = {a: (tgt if b == v else b) for a, b in m.items()}
        maps[k] = m
        if len(set(m.values())) == 1:
            log.append(f"{k}: dropped (one value left)")
    return maps, log


def main():
    keep, tot, series = subset()
    split = split_of(keep)
    df, ratings = nodules(keep, split)
    df.to_csv(OUT / "nodules_all_clusters.csv", index=False)
    ratings.to_json(OUT / "ratings_all.json", orient="records")
    json.dump({"patients": keep, "bytes": tot, "n_series": len(series)}, open(OUT / "subset.json", "w"), indent=1)
    json.dump(split, open(OUT / "split.json", "w"), indent=1)
    inc = df[df.included].copy()
    for k in L["concepts"]:
        inc[k] = inc[f"{k}_median"].map(round_half_up)
    for mode in ("round_half_up", "drop_halves"):
        inc[f"malig_{mode}"] = inc.malignancy_median.map(lambda m: malignancy_label(m, mode))
    inc.to_csv(OUT / "nodules_included.csv", index=False)
    print(f"subset: {len(keep)} patients, {len(series)} CT series, {tot / 1e9:.2f} GB")
    print("patients per split:", pd.Series(split).value_counts().to_dict())
    print(f"clusters: {len(df)}; readers per cluster {df.n_readers.value_counts().sort_index().to_dict()}; "
          f">4 readers (clustering errors?) {int((df.n_readers > 4).sum())}")
    print(f"included (>= {L['min_readers']} readers, >= {L['min_diameter_mm']} mm): {len(inc)} nodules from "
          f"{inc.patient_id.nunique()} patients; per split {inc.split.value_counts().to_dict()}")
    print("malignancy median distribution:", inc.malignancy_median.value_counts().sort_index().to_dict())
    for mode in ("round_half_up", "drop_halves"):
        t = pd.crosstab(inc[f"malig_{mode}"].fillna(-1).astype(int).map({-1: "dropped", 0: "benign", 1: "malignant"}),
                        inc.split)
        print(f"\nmalignancy ({mode}):\n{t.to_string()}")
    for mode in ("round_half_up", "drop_halves"):
        lab = inc[inc[f"malig_{mode}"].notna()]
        maps, log = grouping(lab)
        print(f"\ngrouping rule triggers (labelled nodules, malignancy {mode}): {log or 'none'}")
    lab = inc[inc.malig_round_half_up.notna()]
    print("\nconcept value counts (malignancy round_half_up set), train / val / test:")
    for k in L["concepts"]:
        t = pd.crosstab(lab[k], lab.split).reindex(columns=["train", "val", "test"], fill_value=0)
        t["lt10_train_or_val"] = (t.train < 10) | (t.val < 10)
        print(f"-- {k}\n{t.to_string()}")


if __name__ == "__main__":
    main()
