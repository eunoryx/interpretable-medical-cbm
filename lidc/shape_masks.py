"""LIDC SHAPE step 1 (CPU, no model): for every TRAIN/VAL nodule of the main analysis set
  (a) a reader-fraction mask in the exact crop frame (3 x 224 x 224, uint8 = 100 x fraction of readers), and
  (b) per-reader 3D/2D shape features from the reader outlines, averaged over readers.
Test nodules are never touched. Pre-registered in config.LIDC_SHAPE.

    python -m lidc.shape_masks            # resumable (existing masks are kept)
    python -m lidc.shape_masks --check    # also writes overlay PNGs for a visual alignment check
"""
import argparse
import json

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from PIL import Image
from scipy.spatial import ConvexHull
from skimage import measure

import config as C
from lidc._compat import pl
from lidc.table import analysis

L, S = C.LIDC, C.LIDC_SHAPE
OUT = S["results"]


def _poly(c):
    m = c.to_matrix(include_k=False).astype(float)
    if (m[0] != m[-1]).any():
        m = np.vstack([m, m[:1]])
    return m


def reader_slice_mask(ann, z, r0, r1, c0, c1):
    """pylidc's filling rule (inclusion filled, contour points removed, exclusion removed) on the crop's voxel box."""
    ii, jj = np.mgrid[r0:r1, c0:c1]
    pts = np.c_[ii.ravel(), jj.ravel()]
    m = np.zeros(ii.size, bool)
    cs = [c for c in ann.contours if abs(c.image_z_position - z) < 0.05]
    for c in cs:
        if c.inclusion:
            P = _poly(c)
            m |= MPath(P, closed=True).contains_points(pts)
    m = m.reshape(ii.shape)
    for c in cs:
        P = _poly(c).astype(int)
        if not c.inclusion:
            m &= ~MPath(P, closed=True).contains_points(pts).reshape(ii.shape)
        k = (P[:, 0] >= r0) & (P[:, 0] < r1) & (P[:, 1] >= c0) & (P[:, 1] < c1)
        m[P[k, 0] - r0, P[k, 1] - c0] = False
    return m


def crop_mask(anns, row, col, zs, ps):
    hr = hc = L["crop_mm"] / 2 / ps
    r0, r1, c0, c1 = int(round(row - hr)), int(round(row + hr)), int(round(col - hc)), int(round(col + hc))
    out = []
    for z in zs:
        frac = np.mean([reader_slice_mask(a, z, r0, r1, c0, c1) for a in anns], 0).astype(np.float32)
        out.append(np.asarray(Image.fromarray(frac).resize((L["img_size"], L["img_size"]), Image.BILINEAR)))
    return np.clip(np.round(np.stack(out) * 100), 0, 100).astype(np.uint8)


def _contour_feats(sl, ps):
    lab = measure.label(sl)
    if lab.max() == 0:
        return {}
    rp = max(measure.regionprops(lab), key=lambda r: r.area)
    img = np.pad(rp.image, 2)
    A, P = rp.area * ps * ps, max(rp.perimeter, 1e-6) * ps
    hull = measure.regionprops(np.pad(rp.convex_image, 2).astype(int))[0]
    f = {"circularity_2d": 4 * np.pi * A / P ** 2, "solidity_2d": rp.solidity,
         "convexity_2d": hull.perimeter / max(rp.perimeter, 1e-6), "eccentricity_2d": rp.eccentricity}
    cont = max(measure.find_contours(img.astype(float), 0.5), key=len)
    if len(cont) < 8:
        return f
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cont, axis=0), axis=1))]
    t = np.linspace(0, d[-1], 128, endpoint=False)
    xy = np.c_[np.interp(t, d, cont[:, 0]), np.interp(t, d, cont[:, 1])]
    r = np.linalg.norm(xy - xy.mean(0), axis=1)
    f["radial_cv_2d"] = r.std() / max(r.mean(), 1e-6)
    pw = np.abs(np.fft.rfft(r - r.mean())) ** 2
    f["radial_roughness_2d"] = pw[S["a_hf_harmonic"] + 1:].sum() / max(pw[1:].sum(), 1e-12)
    try:
        h = ConvexHull(xy)
        eq = h.equations                                         # inside: a.x + b <= 0 for every facet
        depth = np.min(np.abs(xy @ eq[:, :2].T + eq[:, 2]), 1)   # distance to the nearest hull edge line
        thr = S["a_concavity_depth"] * np.sqrt(rp.area / np.pi)
        on = depth > thr
        f["n_concavities_2d"] = int(on.any()) if on.all() else int(np.sum(on & ~np.roll(on, 1)))
    except Exception:
        pass
    return f


def reader_feats(a, ps, zsp):
    m = a.boolean_mask()
    sp = np.array([ps, ps, zsp])
    f = {}
    V = m.sum() * sp.prod()
    f["log_volume"] = np.log1p(V)
    f["log_diameter"] = np.log1p(a.diameter)
    try:
        v, fc, _, _ = measure.marching_cubes(np.pad(m, 1).astype(np.float32), 0.5, spacing=tuple(sp))
        Asurf = measure.mesh_surface_area(v, fc)
        f["log_surface"] = np.log1p(Asurf)
        f["sphericity_3d"] = np.pi ** (1 / 3) * (6 * V) ** (2 / 3) / Asurf
    except Exception:
        pass
    idx = np.argwhere(m).astype(float)
    corners = (idx[:, None, :] + np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T[None]).reshape(-1, 3) * sp
    try:
        f["solidity_3d"] = V / ConvexHull(np.unique(corners, axis=0)).volume
    except Exception:
        pass
    f["extent_3d"] = V / np.prod(corners.max(0) - corners.min(0))
    xyz = idx * sp
    if len(xyz) > 3:
        ev = np.sort(np.linalg.eigvalsh(np.cov(xyz.T)))[::-1]
        f["elongation_3d"] = np.sqrt(ev[1] / ev[0]) if ev[0] > 0 else np.nan
        f["flatness_3d"] = np.sqrt(max(ev[2], 0) / ev[0]) if ev[0] > 0 else np.nan
    k = int(np.argmax(m.sum((0, 1))))
    f.update(_contour_feats(m[:, :, k], ps))
    return f


def main(check=False):
    OUT.mkdir(parents=True, exist_ok=True)
    lab, kept, vocab = analysis()                         # train + val only
    assert set(lab.split) <= {"train", "val"}
    meta = pd.read_csv(L["results"] / "data" / "crops_meta.csv").drop_duplicates(["patient_id", "series_uid", "nodule"], keep="last")
    lab = lab.merge(meta[["patient_id", "series_uid", "nodule"]], on=["patient_id", "series_uid", "nodule"])
    rows, bad = [], []
    for (pid, uid), g in lab.groupby(["patient_id", "series_uid"]):
        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == uid).first()
        cl = scan.cluster_annotations(verbose=False)
        zsp = float(scan.slice_spacing)
        for n in g.itertuples():
            anns = cl[n.nodule]
            c = np.array([a.centroid for a in anns]).mean(0)
            if abs(c[0] - n.centroid_row) > 0.5 or abs(c[1] - n.centroid_col) > 0.5 or len(anns) != n.n_readers:
                bad.append(n.file); continue                 # cluster order changed -> do not guess
            ps = float(n.pixel_spacing)
            mp = S["masks"] / n.file.replace(".npy", "_mask.npy")
            if not mp.exists():
                mp.parent.mkdir(parents=True, exist_ok=True)
                np.save(mp, crop_mask(anns, n.centroid_row, n.centroid_col, json.loads(n.slice_z), ps))
            rf = pd.DataFrame([reader_feats(a, ps, zsp) for a in anns]).mean()
            rows.append({"file": n.file, "split": n.split, "patient_id": pid, **rf.to_dict()})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shape_features.csv", index=False)
    json.dump({"cluster_mismatch": bad}, open(OUT / "shape_masks_issues.json", "w"), indent=1)
    msk = np.stack([np.load(S["masks"] / f.replace(".npy", "_mask.npy"))[1] for f in df.file]) / 100
    print(f"nodules: {len(df)} (train {int((df.split == 'train').sum())}, val {int((df.split == 'val').sum())}); "
          f"cluster mismatches: {len(bad)}")
    print(f"centre-slice mask: empty in {int((msk.max((1, 2)) == 0).sum())}; median area fraction of crop "
          f"{np.median((msk > 0.5).mean((1, 2))):.4f}")
    print("feature missing rate:\n" + df.drop(columns=["file", "split", "patient_id"]).isna().mean().round(3).to_string())
    print(df.drop(columns=["file", "split", "patient_id"]).describe().T[["mean", "50%", "min", "max"]].round(3).to_string())
    if check:
        ck = OUT / "overlay_check"; ck.mkdir(exist_ok=True)
        for f in df.file.sample(8, random_state=0):
            x = np.load(L["crops"] / f).astype(np.float32)[1]
            m = np.load(S["masks"] / f.replace(".npy", "_mask.npy"))[1] / 100
            rgb = np.stack([x, x, x], -1)
            rgb[..., 0] = np.maximum(rgb[..., 0], 0.8 * (m > 0.5))
            Image.fromarray((np.clip(np.concatenate([np.stack([x] * 3, -1), rgb], 1), 0, 1) * 255).astype(np.uint8)).save(
                ck / (f.split("\\")[-1].split("/")[-1].replace(".npy", ".png")))
        print("overlays:", ck)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true")
    main(ap.parse_args().check)
