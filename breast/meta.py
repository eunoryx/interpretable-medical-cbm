"""BrEaST metadata, concept table and cross-validation folds (rules in config.BREAST).

    python -m breast.meta          # writes results/breast/data/{cases.csv, folds.csv, fold_counts.csv, ...}

Reads only the clinical .xlsx (no images). The fold assignment depends on the benign/malignant label
(stratification) and the seed only.
"""
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import config as C

B = C.BREAST
HEADS = list(B["concepts"])
SIZES = [len(v) for v in B["concepts"].values()]
OUT = B["results"] / "data"
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


# ---------------------------------------------------------------- xlsx (stdlib; openpyxl is not installed)
def read_xlsx(path) -> pd.DataFrame:
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{_NS}si"):
            ss.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))
    root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))

    def col(ref):
        n = 0
        for ch in re.match(r"[A-Z]+", ref).group():
            n = n * 26 + ord(ch) - 64
        return n - 1

    rows = []
    for row in root.iter(f"{_NS}row"):
        d = {}
        for c in row.findall(f"{_NS}c"):
            v, t = c.find(f"{_NS}v"), c.get("t")
            if t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(f"{_NS}t"))
            elif v is None:
                val = ""
            elif t == "s":
                val = ss[int(v.text)]
            else:
                val = v.text
            d[col(c.get("r"))] = val
        rows.append(d)
    w = max(max(r) for r in rows if r) + 1
    data = [[r.get(i, "") for i in range(w)] for r in rows]
    return pd.DataFrame(data[1:], columns=data[0])


# ---------------------------------------------------------------- concepts
def _margin_parts(s):
    return [p.strip().replace("not circumscribed - ", "") for p in s.split("&")]


def concept_values(raw: pd.DataFrame) -> pd.DataFrame:
    """One column per head, values from config.BREAST['concepts'] (rule written there)."""
    yn = lambda m: np.where(m, "yes", "no")
    M = raw["Margin"].map(_margin_parts)
    known_m = {"circumscribed", "indistinct", "angular", "microlobulated", "spiculated"}
    bad = set().union(*M) - known_m
    assert not bad, f"unknown margin values {bad}"
    shape = raw["Shape"].map({"irregular": "irregular", "oval": "oval/round", "round": "oval/round"})
    echo = raw["Echogenicity"].map({"hypoechoic": "hypoechoic", "heterogeneous": "heterogeneous",
                                    "anechoic": "other", "isoechoic": "other", "hyperechoic": "other",
                                    "complex cystic/solid": "other"})
    post = raw["Posterior_features"]
    assert set(post) <= {"no", "shadowing", "enhancement", "combined"}, set(post)
    assert set(raw["Halo"]) <= {"no", "yes"} and set(raw["Skin_thickening"]) <= {"no", "yes"}
    assert set(raw["Calcifications"]) <= {"no", "in a mass", "intraductal", "indefinable"}
    out = pd.DataFrame({
        "shape": shape,
        **{f"margin_{k}": yn(M.map(lambda l, k=k: k in l)) for k in
           ["circumscribed", "indistinct", "angular", "microlobulated", "spiculated"]},
        "echogenicity": echo,
        "posterior_shadowing": yn(post.isin(["shadowing", "combined"])),
        "posterior_enhancement": yn(post.isin(["enhancement", "combined"])),
        "halo": raw["Halo"].to_numpy(),
        "calcification": yn(raw["Calcifications"] != "no"),
        "skin_thickening": raw["Skin_thickening"].to_numpy(),
    }, index=raw.index)
    assert list(out.columns) == HEADS
    for h in HEADS:
        assert out[h].notna().all() and set(out[h]) <= set(B["concepts"][h]), h
    return out


def concept_index(df: pd.DataFrame) -> np.ndarray:
    """n x 12 integer targets (index into config.BREAST['concepts'][head])."""
    return np.stack([df[h].map({v: i for i, v in enumerate(B["concepts"][h])}).to_numpy() for h in HEADS],
                    1).astype(np.int64)


def onehot(idx: np.ndarray) -> np.ndarray:
    return np.concatenate([np.eye(k)[idx[:, j]] for j, k in enumerate(SIZES)], 1)


def concept_labels(df: pd.DataFrame) -> dict:
    """Unit-analysis label sets: full = every head value one-vs-rest; grouped = one positive label per head."""
    full, grouped = {}, {}
    for h in HEADS:
        for v in B["concepts"][h]:
            full[f"{h}={v}"] = (df[h] == v).to_numpy().astype(np.int8)
        pos = B["concepts"][h][1:] if len(B["concepts"][h]) > 2 else B["concepts"][h][1:2]
        for v in pos:
            grouped[f"{h}={v}"] = (df[h] == v).to_numpy().astype(np.int8)
    return {"full": full, "grouped": grouped}


# ---------------------------------------------------------------- cases + folds
def load_cases() -> pd.DataFrame:
    raw = read_xlsx(B["xlsx"])
    assert raw["CaseID"].is_unique and raw["Image_filename"].is_unique, "expected one image per patient"
    raw = raw[~raw["Classification"].isin(B["exclude_classification"])].reset_index(drop=True)
    assert set(raw["Classification"]) == set(B["classes"])
    df = pd.DataFrame({"case_id": raw["CaseID"].astype(int), "image": raw["Image_filename"],
                       "pixel_size_cm": pd.to_numeric(raw["Pixel_size"]),
                       "label_name": raw["Classification"]})
    df["label"] = df["label_name"].map({c: i for i, c in enumerate(B["classes"])})
    df = pd.concat([df, concept_values(raw)], axis=1)
    df["image_path"] = df["image"].map(lambda f: str(B["root"] / f))
    return df.sort_values("case_id").reset_index(drop=True)


def make_folds(df: pd.DataFrame) -> pd.DataFrame:
    """Long table: repeat, fold, case_id, part in {inner_train, inner_val, outer_test}."""
    y = df["label"].to_numpy()
    rows = []
    for r in B["repeats"]:
        skf = StratifiedKFold(B["n_folds"], shuffle=True, random_state=r)
        seen_test = set()
        for f, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            itr, iva = train_test_split(tr, test_size=B["inner_val_frac"], stratify=y[tr], random_state=r)
            ids = {p: set(df.case_id.iloc[ix]) for p, ix in
                   [("inner_train", itr), ("inner_val", iva), ("outer_test", te)]}
            assert not (ids["inner_train"] & ids["inner_val"]) and not (ids["outer_test"] & (ids["inner_train"] | ids["inner_val"]))
            assert len(ids["inner_train"] | ids["inner_val"] | ids["outer_test"]) == len(df)
            seen_test |= ids["outer_test"]
            for p, s in ids.items():
                rows += [{"repeat": r, "fold": f, "case_id": c, "part": p} for c in sorted(s)]
        assert len(seen_test) == len(df), "every case must be in exactly one outer test fold per repeat"
    return pd.DataFrame(rows)


def fold_parts(repeat: int, fold: int, cases=None, folds=None) -> dict:
    """{part: DataFrame of cases}. Callers must not ask for outer_test before the final run."""
    cases = load_cases() if cases is None else cases
    folds = pd.read_csv(OUT / "folds.csv") if folds is None else folds
    f = folds[(folds.repeat == repeat) & (folds.fold == fold)]
    idx = cases.set_index("case_id")
    return {p: idx.loc[sorted(g.case_id)].reset_index() for p, g in f.groupby("part")}


def fold_counts(df, folds) -> pd.DataFrame:
    lab = concept_labels(df)["full"]
    rows = []
    for (r, f, p), g in folds.groupby(["repeat", "fold", "part"]):
        m = df.case_id.isin(g.case_id).to_numpy()
        d = {"repeat": r, "fold": f, "part": p, "n": int(m.sum()),
             **{c: int((df.label.to_numpy()[m] == i).sum()) for i, c in enumerate(B["classes"])}}
        d.update({k: int(v[m].sum()) for k, v in lab.items()})
        rows.append(d)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_cases()
    folds = make_folds(df)
    if (OUT / "folds.csv").exists():
        old = pd.read_csv(OUT / "folds.csv")
        assert old.equals(folds), "folds.csv exists and differs - folds are fixed once written"
    df.drop(columns="image_path").to_csv(OUT / "cases.csv", index=False)
    folds.to_csv(OUT / "folds.csv", index=False)
    cnt = fold_counts(df, folds)
    cnt.to_csv(OUT / "fold_counts.csv", index=False)

    lab = concept_labels(df)["full"]
    tot = pd.DataFrame({"label": list(lab), "all": [int(v.sum()) for v in lab.values()],
                        "benign": [int(v[df.label == 0].sum()) for v in lab.values()],
                        "malignant": [int(v[df.label == 1].sum()) for v in lab.values()]})
    tot.to_csv(OUT / "concept_totals.csv", index=False)
    print(f"cases: {len(df)} ({(df.label == 0).sum()} benign / {(df.label == 1).sum()} malignant)")
    print(tot.to_string(index=False))
    mm = cnt.groupby("part")[["n"] + B["classes"] + list(lab)].agg(["min", "max"]).T.unstack()
    mm.to_csv(OUT / "fold_counts_minmax.csv")
    print("\nmin/max over 15 folds:\n" + mm.to_string())
    lt10 = {p: [k for k in lab if cnt[cnt.part == p][k].min() < 10] for p in ("inner_train", "inner_val", "outer_test")}
    print("\nvalues with < 10 positives in at least one fold:", lt10)


if __name__ == "__main__":
    main()
