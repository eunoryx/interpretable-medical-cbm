"""Label-free duplicate / near-duplicate check of BUS-BRA (SAE extra pool) against BrEaST.

    python -m breast.dupcheck

Same method as the HAM10000 check: L2-normalised 512-d features (ImageNet ResNet-18 here, so the check does
not depend on a fold), nearest-neighbour cosine of every BrEaST image against BUS-BRA, flags at 0.95 / 0.98,
calibrated against BUS-BRA same-patient image pairs (patient ID column only is read from BUS-BRA's csv).
Exact duplicates: md5 of the grey pixels; near-exact: 64-bit difference hash, Hamming distance <= 4.
Removal rule (config.BREAST['dup_remove_cos']): any BUS-BRA image with cosine >= 0.95 to any BrEaST image, or
a hash match, is removed from the pool for every fold. Writes results/breast/data/dupcheck/.
"""
import hashlib

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

import config as C
from breast.data import UnlabelledImages, build_transform, busbra_images, load_square
from data import make_loader

B = C.BREAST
OUT = B["results"] / "data" / "dupcheck"


def busbra_pool():
    """Kept BUS-BRA image paths: duplicate rule, then the overlay rule (with its < busbra_min_keep fallback)."""
    k = pd.read_csv(OUT / "busbra_pool.csv")
    if B.get("busbra_exclude_overlays"):
        ov = pd.read_csv(OUT / "busbra_overlays.csv")        # must exist: python -m breast.busbra_overlays
        k = k.merge(ov[["path", "overlay"]], on="path", how="left")
        assert k.overlay.notna().all()
        if int((k.keep & ~k.overlay.astype(bool)).sum()) >= B["busbra_min_keep"]:
            k["keep"] = k.keep & ~k.overlay.astype(bool)
    return [p for p, keep in zip(k.path, k.keep) if keep]


@torch.no_grad()
def feats(paths, device):
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    loader = make_loader(UnlabelledImages(paths, build_transform(False)), 64, 2)
    out = [net(x.to(device)).float().cpu() for x, _, _ in loader]
    f = torch.cat(out).numpy()
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def hashes(paths):
    md5, dh = [], []
    for p in paths:
        im = Image.open(p)
        g = np.asarray(im.convert("L"))
        md5.append(hashlib.md5(g.tobytes()).hexdigest())
        s = np.asarray(load_square(p, side=9).resize((9, 8)), dtype=np.int16)
        dh.append(np.packbits((s[:, 1:] > s[:, :-1]).ravel()).tobytes())
    return md5, dh


def hamming(a, b):
    return bin(int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).count("1")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = pd.read_csv(B["results"] / "data" / "cases.csv", usecols=["case_id", "image"])   # no labels
    bp = [B["root"] / i for i in cases.image]
    up = busbra_images()
    print(f"BrEaST {len(bp)} images | BUS-BRA {len(up)} images")

    # BUS-BRA same-patient reference (patient id only)
    d = pd.read_csv(B["busbra_root"] / "bus_data.csv", usecols=["ID", "Case"])     # image id + patient only
    m = dict(zip(d["ID"].astype(str), d["Case"].astype(str)))
    pid = [m.get(p.stem) for p in up]
    print(f"patient ids from bus_data.csv column Case ({sum(x is not None for x in pid)} matched, "
          f"{len(set(pid))} patients)")
    Fb, Fu = feats(bp, device), feats(up, device)
    if pid is not None:
        pid = np.array(pid, dtype=object)
        same = []
        for q in pd.unique(pid[pid != None]):
            ix = np.where(pid == q)[0]
            if len(ix) > 1:
                same.append(float(Fu[ix[0]] @ Fu[ix[1]]))
        print("BUS-BRA same-patient pairs cosine: median %.3f, 5th pct %.3f, max %.4f (n=%d)"
              % (np.median(same), np.percentile(same, 5), np.max(same), len(same)))
        pd.Series(same, name="cos").to_csv(OUT / "busbra_same_patient_cos.csv", index=False)
    S = Fb @ Fu.T
    mx_b = S.max(1)
    lo, hi = B["dup_flag_cos"]
    print(f"BrEaST -> nearest BUS-BRA cosine: median {np.median(mx_b):.3f}, max {mx_b.max():.4f}, "
          f"n>={lo} {(mx_b >= lo).sum()}, n>={hi} {(mx_b >= hi).sum()}")
    for i in np.argsort(-mx_b)[:5]:
        print(f"   case {cases.case_id.iloc[i]} ~ {up[S[i].argmax()].name}  cos {mx_b[i]:.4f}")

    mb, db = hashes(bp)
    mu, du = hashes(up)
    md5_hit = set(mb) & set(mu)
    dh_pairs = [(i, j) for i in range(len(db)) for j in range(len(du)) if hamming(db[i], du[j]) <= 4]
    print(f"exact pixel (md5) matches: {len(md5_hit)} | dHash Hamming <= 4 pairs: {len(dh_pairs)}")

    mx_u = S.max(0)
    remove = (mx_u >= B["dup_remove_cos"]) | np.isin(mu, list(md5_hit))
    for _, j in dh_pairs:
        remove[j] = True
    pool = pd.DataFrame({"path": [str(p) for p in up], "max_cos_to_breast": mx_u, "keep": ~remove})
    pool.to_csv(OUT / "busbra_pool.csv", index=False)
    pd.DataFrame({"case_id": cases.case_id, "nearest_busbra": [up[j].name for j in S.argmax(1)],
                  "cos": mx_b}).to_csv(OUT / "breast_nearest.csv", index=False)
    print(f"removed from the SAE pool: {int(remove.sum())}; kept {int((~remove).sum())} BUS-BRA images")


if __name__ == "__main__":
    main()
