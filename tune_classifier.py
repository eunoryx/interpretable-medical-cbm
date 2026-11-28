"""Classifier tuning on VAL only.

    python tune_classifier.py sweep            # each CLF_TUNE.grid setting, one seed
    python tune_classifier.py seeds --pick N   # setting N of the grid, on CLF_TUNE.final_seeds;
                                               # the median-val seed is copied to classifier_best.pt
"""
import argparse
import json
import shutil

import pandas as pd

import config as C
from train_classifier import train_run
from utils import fmt

OUT = C.RESULTS_DIR / "classifier"


def setting_name(o):
    return f"lr{o['lr']:g}_ep{o['epochs']}_{o['aug']}"


def sweep():
    rows = []
    for o in C.CLF_TUNE["grid"]:
        cfg, name = {**C.CLF, **o}, setting_name(o)
        print(f"\n##### {name} (seed {C.CLF_TUNE['tune_seed']})")
        r = train_run(cfg, C.CLF_TUNE["tune_seed"], C.CKPT_DIR / "tune" / f"{name}.pt",
                      OUT / "tune" / name, verbose=False)
        rows.append({"setting": name, **r})
        print(fmt(pd.DataFrame([rows[-1]])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tune_sweep.csv", index=False)
    print("\n##### SWEEP (val only, seed %d)" % C.CLF_TUNE["tune_seed"])
    print(fmt(df))


def seeds(pick: int):
    o = C.CLF_TUNE["grid"][pick]
    cfg, name = {**C.CLF, **o}, setting_name(o)
    rows = []
    for s in C.CLF_TUNE["final_seeds"]:
        print(f"\n##### {name} seed {s}")
        r = train_run(cfg, s, C.CKPT_DIR / f"classifier_{name}_seed{s}.pt",
                      OUT / "final" / f"seed{s}", verbose=False)
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = ["val_bal_acc"] + [f"recall_{c}" for c in C.CLASSES]
    summary = pd.DataFrame({"metric": cols, "mean": df[cols].mean().values, "std": df[cols].std(ddof=1).values})

    # Median seed by val balanced accuracy at the picked epoch.
    order = df.sort_values("val_bal_acc").reset_index(drop=True)
    med = order.iloc[len(order) // 2]
    src = C.CKPT_DIR / f"classifier_{name}_seed{int(med.seed)}.pt"
    shutil.copy(src, C.CKPT_DIR / C.CLF["ckpt_name"])
    with open(OUT / "chosen_checkpoint.json", "w") as f:
        json.dump({"setting": name, "overrides": o, "seed": int(med.seed), "epoch": int(med.epoch),
                   "val_bal_acc": float(med.val_bal_acc), "source": src.name}, f, indent=2)

    df.to_csv(OUT / "final_seeds.csv", index=False)
    summary.to_csv(OUT / "final_seeds_summary.csv", index=False)
    print(f"\n##### {name}: per seed (val)")
    print(fmt(df))
    print("\n##### mean ± std over seeds (val)")
    print(fmt(summary))
    print(f"\nMedian seed {int(med.seed)} copied to checkpoints/{C.CLF['ckpt_name']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "seeds"])
    ap.add_argument("--pick", type=int, help="index into CLF_TUNE.grid")
    a = ap.parse_args()
    sweep() if a.mode == "sweep" else seeds(a.pick)
