"""LIDC-IDRI metadata for ALL patients (decisions of 2026-11-23 in config.LIDC). No images, no labels used for
the order or the split.

    python -m lidc.meta_all

Writes results/lidc/data/{order_all.json, split_all.json, nodules.csv}. nodules.csv has one row per annotation
cluster with every reader's rating for every attribute (JSON lists), the derived concept values, malignancy mean
and label, included flag and split.
"""
import json
import math

import numpy as np
import pandas as pd

import config as C
from lidc._compat import pl

L = C.LIDC
OUT = L["results"] / "data"
ATTRS = ["subtlety", "internalStructure", "calcification", "sphericity", "margin", "lobulation", "spiculation",
         "texture", "malignancy"]


def rhu(x):
    return int(math.floor(x + 0.5))


def order_and_split():
    s = pd.DataFrame(json.load(open(OUT / "tcia_ct_series.json")))
    allp = sorted(s.PatientID.unique())
    perm = list(np.random.default_rng(L["subset_seed"]).permutation(allp))       # same seed-0 order as the subset
    sub = list(L["subset_patients"])
    assert perm[:len(sub)] == sub
    order = [p for p in perm if p not in L["exclude_patients"]]
    ps = np.array(sorted(order))
    sp = np.random.default_rng(L["split_seed"]).permutation(ps)
    n = len(sp); a = int(round(L["split_frac"][0] * n)); b = a + int(round(L["split_frac"][1] * n))
    split = {p: ("train" if i < a else "val" if i < b else "test") for i, p in enumerate(sp)}
    return order, split


def main():
    order, split = order_and_split()
    json.dump(order, open(OUT / "order_all.json", "w"), indent=0)
    json.dump(split, open(OUT / "split_all.json", "w"), indent=0)
    rows, failed = [], []
    for scan in pl.query(pl.Scan).filter(pl.Scan.patient_id.in_(order)).all():
        try:
            clusters = scan.cluster_annotations(verbose=False)
        except Exception:
            failed.append(scan.patient_id)       # NOT decided by the user yet: no clusters used
            continue
        zs = np.asarray(scan.slice_zvals, dtype=float)
        for ni, anns in enumerate(clusters):
            cents = np.array([a.centroid for a in anns], dtype=float)
            ci, cj, ck = cents.mean(0)
            r = {"patient_id": scan.patient_id, "series_uid": scan.series_instance_uid, "nodule": ni,
                 "n_readers": len(anns), "diameter_mm": float(np.mean([a.diameter for a in anns])),
                 "centroid_row": ci, "centroid_col": cj,
                 "centroid_z_mm": float(np.interp(ck, np.arange(len(zs)), zs)),
                 "pixel_spacing": scan.pixel_spacing, "slice_thickness_db": scan.slice_thickness,
                 "split": split[scan.patient_id]}
            r["included"] = r["n_readers"] >= L["min_readers"] and r["diameter_mm"] >= L["min_diameter_mm"]
            for k in ATTRS:
                r[f"{k}_ratings"] = json.dumps([int(getattr(a, k)) for a in anns])
            for k in L["ordinal_concepts"]:
                r[k] = rhu(float(np.median([getattr(a, k) for a in anns])))
            cal = [getattr(a, "calcification") for a in anns]
            r["calcification"] = int(sum(c != 6 for c in cal) >= len(cal) / 2)
            mm = float(np.mean([a.malignancy for a in anns]))
            r["malignancy_mean"] = mm
            r["malignancy"] = None if mm == 3 else int(mm > 3)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "nodules.csv", index=False)
    json.dump(sorted(set(failed)), open(OUT / "cluster_failed_new.json", "w"))
    print("NEW clustering failures (not in the excluded 5; pending user decision):", sorted(set(failed)))
    inc = df[df.included]
    print(f"patients: {len(order)} (excluded {len(L['exclude_patients'])}); split {pd.Series(split).value_counts().to_dict()}")
    print(f"patients with >= 1 cluster: {df.patient_id.nunique()}; clusters {len(df)}; included {len(inc)}; "
          f"labelled {inc.malignancy.notna().sum()}")
    print(pd.crosstab(inc.malignancy.map({0: "benign", 1: "malignant"}).fillna("dropped (mean 3)"), inc.split).to_string())


if __name__ == "__main__":
    main()
