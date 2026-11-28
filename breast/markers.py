"""Blind caliper / marker detection on BrEaST images. Reads PIXELS ONLY: the only column read from
cases.csv is the image filename (the case list itself = the 252 benign/malignant cases).

    python -m breast.markers detect     # per-image stats + contact sheets (case IDs only, no labels)
    python -m breast.markers associate  # ONLY after config.BREAST['marker_rule'] is set: marker vs label,
                                        # reported once for documentation

Detection:
  colour  - pixels whose RGB channels differ (chroma = max - min > CHROMA_T) inside the opaque area.
            B-mode ultrasound is grey, so coloured pixels are overlays (calipers, text, colour boxes, Doppler).
  cross   - small bright "+" / "x" marks: white top-hat, then normalised cross-correlation with plus and x
            templates at several sizes; a hit needs score >= CROSS_T.
Contact sheets show every image with its case ID and detected regions outlined; they carry no labels.
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import config as C

B = C.BREAST
OUT = B["results"] / "data" / "markers"
CHROMA_T = 40          # grey images can have small chroma from compression; overlays are saturated
MIN_COLOUR_PX = 20
CROSS_T = 0.80
CROSS_SIZES = (7, 9, 11, 13, 15, 19)


def image_list():
    cases = pd.read_csv(B["results"] / "data" / "cases.csv", usecols=["case_id", "image"])   # no labels read
    return cases


def load_rgba(path):
    im = Image.open(path)
    mode = im.mode
    a = np.asarray(im.convert("RGBA"))
    return a, mode


def templates():
    out = []
    for s in CROSS_SIZES:
        for kind in ("plus", "x"):
            t = np.zeros((s, s), np.float32)
            c = s // 2
            if kind == "plus":
                t[c, :] = 1; t[:, c] = 1
            else:
                np.fill_diagonal(t, 1); np.fill_diagonal(np.fliplr(t), 1)
            out.append((f"{kind}{s}", t))
    return out


def detect_one(path, tmpls):
    a, mode = load_rgba(path)
    rgb, alpha = a[..., :3].astype(np.int16), a[..., 3]
    opaque = alpha > 0
    chroma = rgb.max(-1) - rgb.min(-1)
    colour = (chroma > CHROMA_T) & opaque
    grey = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    grey[~opaque] = 0
    th = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))).astype(np.float32)
    hits = []
    for name, t in tmpls:
        if th.shape[0] < t.shape[0] or th.shape[1] < t.shape[1]:
            continue
        r = cv2.matchTemplate(th, t, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(r >= CROSS_T)
        for y, x in zip(ys, xs):
            # bright enough to be an overlay, not speckle
            if th[y + t.shape[0] // 2, x + t.shape[1] // 2] >= 60:
                hits.append((int(x), int(y), t.shape[0], name, float(r[y, x])))
    # merge nearby hits
    merged = []
    for h in sorted(hits, key=lambda h: -h[4]):
        if all(abs(h[0] - m[0]) > 8 or abs(h[1] - m[1]) > 8 for m in merged):
            merged.append(h)
    n_lbl, lbl = cv2.connectedComponents(colour.astype(np.uint8))
    return {
        "mode": mode, "h": a.shape[0], "w": a.shape[1], "transparent_frac": float((~opaque).mean()),
        "colour_px": int(colour.sum()), "colour_components": int(n_lbl - 1),
        "max_chroma": int(chroma[opaque].max()) if opaque.any() else 0,
        "cross_hits": len(merged), "cross_detail": json.dumps(merged[:20]),
    }, colour, merged


def sheet(rows, imgs, path, cols=6, cell=260):
    n = len(rows)
    rws = (n + cols - 1) // cols
    canvas = np.full((rws * (cell + 22), cols * cell, 3), 255, np.uint8)
    for k, (r, im) in enumerate(zip(rows, imgs)):
        y0, x0 = (k // cols) * (cell + 22), (k % cols) * cell
        h, w = im.shape[:2]
        s = (cell - 4) / max(h, w)
        sm = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        canvas[y0 + 20:y0 + 20 + sm.shape[0], x0 + 2:x0 + 2 + sm.shape[1]] = sm
        txt = f"case {r['case_id']}  col {r['colour_px']}  x {r['cross_hits']}"
        cv2.putText(canvas, txt, (x0 + 3, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    Image.fromarray(canvas).save(path)


def detect():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = image_list()
    tm = templates()
    rows, vis = [], []
    for c in cases.itertuples():
        st, colour, hits = detect_one(B["root"] / c.image, tm)
        rows.append({"case_id": c.case_id, "image": c.image, **st})
        a, _ = load_rgba(B["root"] / c.image)
        v = a[..., :3].copy()
        v[colour] = (255, 0, 255)                          # colour pixels shown in magenta
        for (x, y, s, _, _) in hits:
            cv2.rectangle(v, (x - 3, y - 3), (x + s + 3, y + s + 3), (0, 255, 0), 3)
        vis.append(v)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "detection.csv", index=False)
    per = 36
    for i in range(0, len(df), per):
        sheet(df.iloc[i:i + per].to_dict("records"), vis[i:i + per], OUT / f"sheet_{i // per:02d}.png")
    print(f"{len(df)} images | modes {df['mode'].value_counts().to_dict()}")
    print(f"size h {df.h.min()}-{df.h.max()} (median {df.h.median():.0f}), w {df.w.min()}-{df.w.max()} (median {df.w.median():.0f})")
    print(f"with transparency: {(df.transparent_frac > 0).sum()}")
    print(f"colour pixels > {MIN_COLOUR_PX}: {(df.colour_px > MIN_COLOUR_PX).sum()} images; "
          f"max chroma distribution: {df.max_chroma.describe().round(1).to_dict()}")
    print(f"cross hits >= 1: {(df.cross_hits >= 1).sum()} images (hits per image: {df.cross_hits.value_counts().sort_index().to_dict()})")
    print(f"sheets -> {OUT}")


def associate():
    rule = B["marker_rule"]
    if rule is None:
        raise SystemExit("marker_rule is not set in config.BREAST - decide the handling rule first")
    det = pd.read_csv(OUT / "decision.csv")              # case_id, marker, fan, tint - from the blind review
    cases = pd.read_csv(B["results"] / "data" / "cases.csv")
    m = det.merge(cases[["case_id", "label_name"]], on="case_id")
    out = OUT / "association_once.csv"
    if out.exists():
        raise SystemExit(f"{out} exists - the association is reported once only")
    tabs = []
    for col in ("marker", "fan_shaped", "blue_tint"):
        t = pd.crosstab(m[col], m.label_name, margins=True)
        t.index = [f"{col}={i}" for i in t.index]
        tabs.append(t)
    tab = pd.concat(tabs)
    tab.to_csv(out)
    print("acquisition trait x label (documentation only; computed once, after the rule was fixed):")
    print(tab.to_string())


if __name__ == "__main__":
    {"detect": detect, "associate": associate}[sys.argv[1]]()
