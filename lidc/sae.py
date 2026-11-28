"""LIDC SAE sweep for one backbone (train_sae.train_one/choose reused unchanged: same grid, 200 epochs;
rule fixed in advance: sparsest val L0 with val FVU <= 0.20; train features only for fitting).

    python -m lidc.sae --backbone classifier_seed0
"""
import argparse
import json
import shutil

import numpy as np
import pandas as pd
import torch

import config as C
import train_sae as TS
from lidc.table import analysis
from lidc.train import load_backbone

L = C.LIDC


class BB:
    def __init__(self, name):
        self.run, self.name = name, f"lidc/{name}"
        ck = torch.load(L["ckpts"] / f"{name}.pt", map_location="cpu", weights_only=False)
        self.stamp = f"{name}/epoch{ck['epoch']}"
        self.feat_dir = L["feats"] / name

    def load(self, device="cpu"):
        return load_backbone(self.run, device)[0]

    @staticmethod
    def head(model, f):
        return model.dx(model.probs(model.concept_logits(f))) if hasattr(model, "heads") else model.fc(f)


def pool(bb):
    def ld(p):
        d = np.load(bb.feat_dir / f"{p}.npz", allow_pickle=True)
        assert str(d["stamp"]) == bb.stamp, (p, d["stamp"], bb.stamp)
        return d
    tr, va, aug, ex = ld("train"), ld("val"), ld("train_aug"), ld("extra_train")
    lab, _, _ = analysis()
    tr_ids = set(lab[lab.split == "train"].case_id)
    assert set(tr["case_id"].tolist()) <= tr_ids and set(aug["case_id"].tolist()) <= tr_ids
    split = json.load(open(L["results"] / "data" / "split_all.json"))
    assert all(split[p] == "train" for p in ex["patient_id"]), "extra pool has a non-train patient"
    P = np.concatenate([tr["feats"], aug["feats"], ex["feats"]])
    print(f"{bb.name} | pool {len(tr['feats'])} train + {len(aug['feats'])} aug + {len(ex['feats'])} extra(train pts) = {len(P)}", flush=True)
    return tr["feats"], va["feats"], P


def sweep(name):
    bb = BB(name)
    out, ckd = L["results"] / "sae" / name, L["ckpts"] / "sae" / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "chosen.json").exists():
        print(f"{name}: SAE done, skipping"); return
    data = pool(bb)
    rows = []
    for d in C.SAE["d_hidden_sweep"]:
        for l1 in C.SAE["l1_sweep"]:
            done = TS.finished(ckd / f"sae_d{d}_l1_{l1:g}.pt", bb, len(data[2]))
            rows.append(done if done is not None else TS.train_one(l1, d, data, out, ckd, verbose=False, bb=bb))
    df = pd.DataFrame(rows); df.to_csv(out / "sweep.csv", index=False)
    print(TS.show(df))
    best = TS.choose(df)
    if best is None:
        (out / "chosen.json").write_text(json.dumps({"chosen": None})); print(f"{name}: no setting reaches FVU <= 0.20"); return
    shutil.copy(ckd / f"sae_d{int(best.d_hidden)}_l1_{best.l1:g}.pt", ckd / "sae_best.pt")
    ch = {"backbone": name, "d_hidden": int(best.d_hidden), "l1": float(best.l1), "val_fvu": float(best.val_fvu),
          "val_l0": float(best.val_l0), "pool_size": int(len(data[2]))}
    (out / "chosen.json").write_text(json.dumps(ch, indent=2))
    print(f"Chosen {name}: d{ch['d_hidden']} l1 {ch['l1']:g} (val FVU {ch['val_fvu']:.3f}, L0 {ch['val_l0']:.1f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True)
    sweep(ap.parse_args().backbone)
