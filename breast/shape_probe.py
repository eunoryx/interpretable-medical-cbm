"""BrEaST SHAPE part A (CPU): concept heads from the lesion-mask shape (upper bound), per fold, inner train -> inner
val; outer test never read. Pre-registered in config.BREAST_SHAPE.

    python -m breast.shape_probe
"""
import json
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import ConvexHull
from skimage import measure
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from breast.meta import HEADS, concept_index, load_cases
from breast.train import tag, training_parts

warnings.filterwarnings("ignore")
B, S = C.BREAST, C.BREAST_SHAPE
OUT = S["results"]


def load_mask(case_image):
    im = Image.open(B["root"] / case_image.replace(".png", "_tumor.png")).convert("RGBA")
    im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im).convert("L")
    return np.asarray(im) > S["mask_threshold"]


def shape_feats(m, mm):
    lab = measure.label(m)
    rps = measure.regionprops(lab)
    rp = max(rps, key=lambda r: r.area)
    A, P = rp.area * mm * mm, max(rp.perimeter, 1e-6) * mm
    hull = measure.regionprops(np.pad(rp.convex_image, 2).astype(int))[0]
    h, w = rp.image.shape
    f = {"n_components": len(rps), "log_area_mm2": np.log1p(A), "log_perimeter_mm": np.log1p(P),
         "circularity": 4 * np.pi * rp.area / max(rp.perimeter, 1e-6) ** 2, "solidity": rp.solidity,
         "convexity": hull.perimeter / max(rp.perimeter, 1e-6), "eccentricity": rp.eccentricity,
         "extent": rp.extent, "width_height_ratio": w / h}
    cont = max(measure.find_contours(np.pad(rp.image, 2).astype(float), 0.5), key=len)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cont, axis=0), axis=1))]
    t = np.linspace(0, d[-1], 256, endpoint=False)
    xy = np.c_[np.interp(t, d, cont[:, 0]), np.interp(t, d, cont[:, 1])]
    r = np.linalg.norm(xy - xy.mean(0), axis=1)
    f["radial_cv"] = r.std() / max(r.mean(), 1e-6)
    pw = np.abs(np.fft.rfft(r - r.mean())) ** 2
    f["radial_roughness"] = pw[S["hf_harmonic"] + 1:].sum() / max(pw[1:].sum(), 1e-12)
    eq = ConvexHull(xy).equations
    depth = np.min(np.abs(xy @ eq[:, :2].T + eq[:, 2]), 1)
    on = depth > S["concavity_depth"] * np.sqrt(rp.area / np.pi)
    f["n_concavities"] = int(on.any()) if on.all() else int(np.sum(on & ~np.roll(on, 1)))
    return f


def fit(X, y, seed):
    best = None
    for c in S["C_grid"]:
        sc = []
        for a, b in StratifiedKFold(S["cv_folds"], shuffle=True, random_state=seed).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
            sc.append(balanced_accuracy_score(y[b], m.fit(X[a], y[a]).predict(X[b])))
        if best is None or np.mean(sc) > best[1]:
            best = (c, np.mean(sc))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best[0], class_weight="balanced", max_iter=5000))
    return m.fit(X, y), best[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    sf = pd.DataFrame([{"case_id": r.case_id, **shape_feats(load_mask(r.image), r.pixel_size_cm * 10)}
                       for r in cases.itertuples()])
    sf.to_csv(OUT / "shape_features.csv", index=False)
    fcols = [c for c in sf.columns if c != "case_id"]
    print(f"cases {len(sf)}; >1 mask component in {int((sf.n_components > 1).sum())}\n"
          + sf[fcols].describe().T[["mean", "50%", "min", "max"]].round(3).to_string())
    folds = pd.read_csv(B["results"] / "data" / "folds.csv")
    rows = []
    for r in B["repeats"]:
        for f in range(B["n_folds"]):
            tr, va = training_parts(r, f)
            assert not set(va.case_id) & set(folds[(folds.repeat == r) & (folds.fold == f) & (folds.part == "outer_test")].case_id)
            tr, va = tr.merge(sf, on="case_id"), va.merge(sf, on="case_id")
            ytr_all, yva_all = concept_index(tr), concept_index(va)
            lam = json.loads((B["results"] / "runs" / tag(r, f) / "chosen_lambda.json").read_text())["lam"]
            jres = json.loads((B["results"] / "runs" / tag(r, f) / f"joint_lam{lam:g}" / "result.json").read_text())
            fd = B["feats"] / tag(r, f) / f"joint_lam{lam:g}"
            has_f = (fd / "inner_train.npz").exists()
            if has_f:
                a, b = np.load(fd / "inner_train.npz"), np.load(fd / "inner_val.npz")
                assert (a["case_id"] == tr.case_id.to_numpy()).all() and (b["case_id"] == va.case_id.to_numpy()).all()
            for j, h in enumerate(HEADS + ["malignancy"]):
                ytr = tr.label.to_numpy() if h == "malignancy" else ytr_all[:, j]
                yva = va.label.to_numpy() if h == "malignancy" else yva_all[:, j]
                if len(np.unique(ytr)) < 2 or np.bincount(ytr).min() < S["cv_folds"]:
                    rows.append({"repeat": r, "fold": f, "head": h, "method": "A1 shape (mask)", "status": "too few in inner train"})
                    continue
                m, c = fit(tr[fcols].to_numpy(), ytr, r)
                p = m.predict_proba(va[fcols].to_numpy())
                row = {"repeat": r, "fold": f, "head": h, "method": "A1 shape (mask)", "C": c, "status": "ok",
                       "val_bal_acc": balanced_accuracy_score(yva, p.argmax(1))}
                if h == "malignancy":
                    row["val_auc"] = roc_auc_score(yva, p[:, 1]); rows.append(row); continue
                rows.append(row)
                rows.append({"repeat": r, "fold": f, "head": h, "method": "main joint CBM head", "status": "ok",
                             "val_bal_acc": jres[f"c_{h}"]})
                if has_f:
                    for name, Xa, Xb in (("A2 joint-CBM features", a["feats"], b["feats"]),
                                         ("A3 joint-CBM features + shape", np.c_[a["feats"], tr[fcols]], np.c_[b["feats"], va[fcols]])):
                        m, c = fit(Xa, ytr, r)
                        rows.append({"repeat": r, "fold": f, "head": h, "method": name, "C": c, "status": "ok",
                                     "val_bal_acc": balanced_accuracy_score(yva, m.predict(Xb))})
            print(f"{tag(r, f)} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "A_per_fold.csv", index=False)
    ok = df[df.status == "ok"]
    base = ok[ok.method == "main joint CBM head"].set_index(["repeat", "fold", "head"]).val_bal_acc
    summ = []
    for (h, meth), g in ok[(ok["head"] != "malignancy") & (ok.method != "main joint CBM head")].groupby(["head", "method"]):
        g = g.set_index(["repeat", "fold", "head"])
        gain = g.val_bal_acc - base.loc[g.index]
        need = int(np.ceil(S["min_frac_folds_better"] * len(gain)))
        summ.append({"head": h, "role": "primary" if h in S["primary_heads"] else
                     ("descriptive" if h in S["descriptive_heads"] else "other"), "method": meth, "n_folds": len(gain),
                     "val_bal_acc_mean": g.val_bal_acc.mean(), "joint_head_mean": base.loc[g.index].mean(),
                     "gain_mean": gain.mean(), "folds_better": int((gain > 0).sum()), "folds_needed": need,
                     "improves": bool((gain > 0).sum() >= need and gain.mean() >= S["min_gain"])})
    sm = pd.DataFrame(summ)
    sm["role"] = pd.Categorical(sm.role, ["primary", "descriptive", "other"])
    sm = sm.sort_values(["role", "head", "method"])
    sm.to_csv(OUT / "A_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(sm.round(3).to_string(index=False))
    mal = ok[ok["head"] == "malignancy"]
    print(f"\nmalignancy from mask shape only (15 folds): bal acc {mal.val_bal_acc.mean():.3f} ± {mal.val_bal_acc.std():.3f}, "
          f"AUC {mal.val_auc.mean():.3f} ± {mal.val_auc.std():.3f}")
    skipped = df[df.status != "ok"]
    if len(skipped):
        print("skipped:", skipped.groupby("head").size().to_dict())


if __name__ == "__main__":
    main()
