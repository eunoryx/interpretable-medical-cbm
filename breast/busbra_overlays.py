"""BUS-BRA overlay exclusion (rule in config.BREAST: busbra_exclude_overlays / busbra_min_keep). Pixels only.

    python -m breast.busbra_overlays

Runs breast.markers.detect_one (the detector used for BrEaST, same thresholds) on every BUS-BRA image.
An image is excluded when the detector fires: colour pixels > MIN_COLOUR_PX, or >= 1 cross-template hit.
Writes results/breast/data/dupcheck/busbra_overlays.csv and a contact sheet of a sample of flagged and
unflagged images; breast.dupcheck.busbra_pool() applies the result.
"""
import numpy as np
import pandas as pd
from PIL import Image

import config as C
from breast.data import busbra_images
from breast.markers import MIN_COLOUR_PX, detect_one, load_rgba, sheet, templates

B = C.BREAST
OUT = B["results"] / "data" / "dupcheck"


def main():
    tm = templates()
    rows, keepvis, flagvis = [], [], []
    for i, p in enumerate(busbra_images()):
        st, colour, hits = detect_one(p, tm)
        fires = st["colour_px"] > MIN_COLOUR_PX or st["cross_hits"] >= 1
        rows.append({"path": str(p), "colour_px": st["colour_px"], "cross_hits": st["cross_hits"], "overlay": fires})
        if (fires and len(flagvis) < 18) or (not fires and len(keepvis) < 18):
            import cv2
            a, _ = load_rgba(p)
            v = a[..., :3].copy()
            v[colour] = (255, 0, 255)
            for (x, y, s, _, _) in hits:
                cv2.rectangle(v, (x - 3, y - 3), (x + s + 3, y + s + 3), (0, 255, 0), 2)
            (flagvis if fires else keepvis).append(({"case_id": p.stem, **st}, v))
        if i % 300 == 0:
            print(f"  {i} images")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "busbra_overlays.csv", index=False)
    for name, vis in (("flagged", flagvis), ("kept", keepvis)):
        if vis:
            sheet([r for r, _ in vis], [v for _, v in vis], OUT / f"busbra_overlay_{name}_sample.png")
    dup = pd.read_csv(OUT / "busbra_pool.csv")
    both = dup.merge(df[["path", "overlay"]], on="path")
    remain = int((both.keep & ~both.overlay).sum())
    print(f"BUS-BRA {len(df)} images: overlay detector fires on {int(df.overlay.sum())} "
          f"(colour {int((df.colour_px > MIN_COLOUR_PX).sum())}, cross {int((df.cross_hits >= 1).sum())})")
    print(f"after duplicate rule + overlay rule: {remain} remain "
          + ("(>= %d -> overlay rule applied)" % B["busbra_min_keep"] if remain >= B["busbra_min_keep"]
             else "(< %d -> fallback: keep all, duplicate rule only)" % B["busbra_min_keep"]))


if __name__ == "__main__":
    main()
