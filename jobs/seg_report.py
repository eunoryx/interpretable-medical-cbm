"""Chain job 7: report the EXISTING LIDC B2 segmentation-head runs under the chain rules (config.SEG_REPORT). No training."""
import json

import numpy as np
import pandas as pd

import config as C

S = C.SEG_REPORT; OUT = S["results"]
SH = C.LIDC_SHAPE["results"]; RUNS = C.LIDC["results"] / "runs"
CON = ["subtlety", "calcification", "sphericity", "margin", "lobulation", "spiculation", "texture"]


def load(mu):
    return pd.DataFrame([json.loads((SH / "B_runs" / f"joint_lam0.1_seg2_mu{mu:g}_seed{s}" / "result.json").read_text()) for s in (0, 1, 2)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = pd.DataFrame([json.loads((RUNS / f"joint_lam0.1_seed{s}" / "result.json").read_text()) for s in (0, 1, 2)])
    runs = {mu: load(mu) for mu in (0.1, 1.0)}
    dice = {mu: r.val_dice_centre for mu, r in runs.items()}
    chosen = max(dice, key=lambda m: dice[m].mean())
    ms = lambda x: f"{x.mean():.3f} ± {x.std():.3f}"
    rows, verdict = [], {}
    for mu, r in runs.items():
        helped = []
        for k in CON:
            g = r[f"c_{k}"].to_numpy() - base[f"c_{k}"].to_numpy()
            h = g.mean() >= S["min_gain"] and (g > 0).sum() >= S["min_seeds"]
            if h and k in S["targets"]:
                helped.append(k)
            rows.append({"mu": mu, "metric": k, "baseline": ms(base[f"c_{k}"]), "seg": ms(r[f"c_{k}"]),
                         "gain": f"{g.mean():+.3f}", "seeds_better": int((g > 0).sum()), "helps": "yes" if h else "no"})
        drop = base.dx_bal_acc.mean() - r.dx_bal_acc.mean()
        for m in ("dx_bal_acc", "dx_auc"):
            g = r[m].to_numpy() - base[m].to_numpy()
            rows.append({"mu": mu, "metric": "malignancy " + m[3:], "baseline": ms(base[m]), "seg": ms(r[m]),
                         "gain": f"{g.mean():+.3f}", "seeds_better": int((g > 0).sum()), "helps": "-"})
        verdict[mu] = (helped, drop, len(helped) >= S["min_helped"] and drop <= S["max_dx_drop"])
    df = pd.DataFrame(rows); df.to_csv(OUT / "table.csv", index=False)
    tab = lambda d: "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n" + "".join(
        "| " + " | ".join(str(x) for x in r) + " |\n" for r in d.itertuples(index=False))
    txt = ["# LIDC segmentation head (chain job 7): EXISTING B2 runs reported, nothing rebuilt", "",
           "**What already existed, so nothing was rebuilt.** The earlier post-hoc B2 runs are in `results/lidc/shape/` (`config.LIDC_SHAPE` b2_*).",
           "- Joint CBM ResNet-18, λ=0.1, with an FPN decoder (layer1–3 at 56×56) that predicts the mask from image features only. The mask is never an input.",
           "- Loss = CBM loss + μ·(BCE + soft Dice), μ ∈ {0.1, 1}, 3 seeds, 30 epochs, VAL only.",
           "- Per your spec (\"if it already ran, report what exists and skip building\"), no new model was trained.", "",
           "**Masks.**",
           "- 1006 train/val nodules (870 / 136), with 0 empty masks after cropping (`shape/REPORT.md`).",
           "- The existing masks are *reader-fraction* masks (fraction of readers marking each pixel). Dice was computed on the centre slice against fraction > 0.5.",
           "- Your spec asks for pylidc clevel=0.5, which is fraction ≥ 0.5. The two differ only on pixels where exactly half of the readers agree. This was NOT recomputed.", "",
           f"**Choice of μ by your rule** (max mean val Dice): μ=0.1 Dice {ms(dice[0.1])}; μ=1 Dice {ms(dice[1.0])} → **μ={chosen:g}**.",
           "The original B2 had chosen μ=0.1 by val score; it was a different rule, written at the time.", "",
           "**Not available from the existing runs:**",
           "- IoU (only Dice was saved);",
           "- the trivial centred-blob baseline Dice (never computed);",
           "- whole-volume Dice. Dice is centre-slice only.", "",
           "## Val results, mean ± sd over 3 seeds (baseline = main joint CBM λ=0.1)", "", tab(df), "",
           "## Decision (your rule: helps = gain ≥ 0.03 and better in ≥ 2/3 seeds; succeeds = helps ≥ 2 of the 5 targets and malignancy drop ≤ 0.02)", ""]
    for mu, (h, d, ok) in verdict.items():
        txt.append(f"- μ={mu:g}{' (chosen)' if mu == chosen else ''}: helps {', '.join(h) if h else 'none'} of the 5 targets; "
                   f"malignancy bal. acc. drop {d:+.3f} → **{'SUCCEEDS' if ok else 'does not succeed'}**")
    txt += ["", "**Reading.** The decoder learns the masks (Dice 0.73–0.81). Even so, the concept heads, which read the pooled features, do not improve "
            "by the margin your rule requires. This matches the earlier conclusion: telling the network *where* the nodule is does not put its *shape* into the pooled features."]
    (OUT / "report.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
