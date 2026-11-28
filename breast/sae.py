"""BrEaST SAE sweep for one fold and backbone. Reuses train_sae.train_one / choose unchanged
(same grid, 200 epochs, global normalisation, resampling; rule: sparsest inner-val L0 with inner-val FVU <= 0.20).

    python -m breast.sae --repeat 0 --fold 0 --backbone classifier

Pool = inner-train clean + inner-train x 30 augmented views + BUS-BRA (duplicate rule applied).
Monitoring / choice = inner-val clean features. Guard: no inner-val or outer-test case is in the pool.
"""
import argparse
import json
import shutil

import numpy as np
import pandas as pd
import torch

import config as C
import train_sae as TS
from breast.meta import OUT as DATA_OUT
from breast.train import load_backbone, tag

B = C.BREAST


class FoldBackbone:
    """Minimal stand-in for backbones.Backbone so train_sae.train_one can be reused as is."""

    def __init__(self, r, f, name):
        self.r, self.f, self.run = r, f, name
        self.name = f"breast/{tag(r, f)}/{name}"
        ck = torch.load(B["ckpts"] / tag(r, f) / f"{name}.pt", map_location="cpu", weights_only=False)
        self.stamp = f"{tag(r, f)}/{name}/epoch{ck['epoch']}"
        self.feat_dir = B["feats"] / tag(r, f) / name

    def load(self, device="cpu"):
        return load_backbone(self.r, self.f, self.run, device)[0]

    @staticmethod
    def head(model, f):
        if hasattr(model, "heads"):
            return model.dx(model.probs(model.concept_logits(f)))
        return model.fc(f)

    def sae_results(self):
        return B["results"] / "sae" / tag(self.r, self.f) / self.run

    def sae_ckpts(self):
        return B["ckpts"] / "sae" / tag(self.r, self.f) / self.run


def load_pool(bb: FoldBackbone):
    def ld(part):
        d = np.load(bb.feat_dir / f"{part}.npz", allow_pickle=True)
        if str(d["stamp"]) != bb.stamp:
            raise ValueError(f"{part}.npz stamp {d['stamp']} != {bb.stamp}")
        return d
    tr, va, aug, bus = ld("inner_train"), ld("inner_val"), ld("inner_train_aug"), ld("busbra")
    folds = pd.read_csv(DATA_OUT / "folds.csv")
    f = folds[(folds.repeat == bb.r) & (folds.fold == bb.f)]
    forbidden = set(f[f.part.isin(["inner_val", "outer_test"])].case_id)
    allowed = set(f[f.part == "inner_train"].case_id)
    pool_ids = set(tr["case_id"].tolist()) | set(aug["case_id"].tolist())
    assert pool_ids <= allowed and not (pool_ids & forbidden), "SAE pool contains a non-inner-train case"
    kept = set(pd.read_csv(B["results"] / "data" / "dupcheck" / "busbra_pool.csv").query("keep").path)
    assert set(bus["paths"].tolist()) <= kept, "BUS-BRA image removed by the duplicate rule is in the pool"
    guard = {"pool_breast_cases": len(pool_ids), "overlap_with_inner_val_or_outer_test": 0,
             "busbra_images": len(bus["paths"]), "busbra_removed_by_dup_rule_present": 0}
    pool = np.concatenate([tr["feats"], aug["feats"], bus["feats"]])
    print(f"{bb.name} | SAE pool: {len(tr['feats'])} inner-train + {len(aug['feats'])} aug views + "
          f"{len(bus['feats'])} BUS-BRA = {len(pool)} | guard OK: {guard}")
    return (tr["feats"], va["feats"], pool), guard


def sweep(r, f, name):
    bb = FoldBackbone(r, f, name)
    out, ckd = bb.sae_results(), bb.sae_ckpts()
    out.mkdir(parents=True, exist_ok=True)
    data, guard = load_pool(bb)
    (out / "pool_guard.json").write_text(json.dumps(guard, indent=2))
    rows = []
    for d in C.SAE["d_hidden_sweep"]:
        for l1 in C.SAE["l1_sweep"]:
            done = TS.finished(ckd / f"sae_d{d}_l1_{l1:g}.pt", bb, len(data[2]))
            if done is not None:
                print(f"  d{d} l1 {l1:g}: reusing finished checkpoint (val FVU {done['val_fvu']:.3f})")
                rows.append(done)
                continue
            print(f"\n##### {bb.name}: d_hidden = {d}, lambda = {l1:g}")
            rows.append(TS.train_one(l1, d, data, out, ckd, verbose=False, bb=bb))
            print(f"  val FVU {rows[-1]['val_fvu']:.3f}  val L0 {rows[-1]['val_l0']:.1f}  dead {rows[-1]['dead_train']}"
                  f"  ({rows[-1]['minutes']:.1f} min)")
    df = pd.DataFrame(rows)
    df.to_csv(out / "sweep.csv", index=False)
    best = TS.choose(df)
    print(f"\n##### SWEEP {bb.name} (train = inner-train clean, val = inner-val clean)")
    print(TS.show(df))
    if best is None:
        print(f"No setting reaches inner-val FVU <= {C.SAE['max_val_fvu']}; nothing chosen.")
        (out / "chosen.json").write_text(json.dumps({"chosen": None}))
        return None
    src = ckd / f"sae_d{int(best.d_hidden)}_l1_{best.l1:g}.pt"
    shutil.copy(src, ckd / "sae_best.pt")
    ch = {"backbone": bb.name, "d_hidden": int(best.d_hidden), "l1": float(best.l1),
          "rule": f"sparsest inner-val L0 with inner-val FVU <= {C.SAE['max_val_fvu']}",
          "val_fvu": float(best.val_fvu), "val_l0": float(best.val_l0), "source": str(src)}
    (out / "chosen.json").write_text(json.dumps(ch, indent=2))
    print(f"Chosen: d_hidden {ch['d_hidden']}, lambda {ch['l1']:g} (inner-val FVU {ch['val_fvu']:.3f}, L0 {ch['val_l0']:.1f})")
    return ch


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--backbone", required=True, help="classifier | joint_lam<l> | independent")
    a = ap.parse_args()
    sweep(a.repeat, a.fold, a.backbone)
