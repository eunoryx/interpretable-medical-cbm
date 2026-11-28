"""Sparse autoencoder on a frozen backbone's 512-d features (Study 1 classifier or a Study 2 CBM).

    python train_sae.py                          # sweep d_hidden_sweep x l1_sweep, pick on val (no labels)
    python train_sae.py --l1 1e-3 --d-hidden 1024  # one setting
    python train_sae.py --extra-dir /path/to/HAM10000   # add unlabelled extra images to the pool

Training pool = Derm7pt train features (clean) + SAE.aug_views augmented views of the
same train images + optional extra unlabelled images. Missing or stale cached features
are extracted automatically through the frozen classifier.
Val features (clean Derm7pt val) are used only for monitoring and choosing. Test is never read.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config as C
from backbones import CLASSIFIER, Backbone, get
from models import SparseAutoencoder
from utils import fmt, set_seed

import extract_features as EF



class FeatureNorm:
    """Normalisation fitted on the SAE training pool only."""

    def __init__(self, x: np.ndarray, mode: str):
        self.mode = mode
        self.mean = x.mean(0)
        if mode == "global":
            c = x - self.mean
            self.scale = np.full(x.shape[1], np.sqrt((c ** 2).sum(1).mean() / x.shape[1]))
        elif mode == "zscore":
            self.scale = x.std(0) + 1e-6
        else:
            raise ValueError(mode)

    def __call__(self, x):
        return (x - self.mean) / self.scale

    def inverse(self, z):
        return z * self.scale + self.mean

    def state(self):
        return {"mode": self.mode, "mean": self.mean, "scale": self.scale}


def pool_tag(extra_dir):
    t = "train"
    if C.SAE["aug_views"]:
        t += f"+aug{C.SAE['aug_views']}"
    if extra_dir:
        t += "+" + Path(extra_dir).name
    return t


def _split_feats(bb, split):
    d = np.load(bb.feat_dir / f"{split}.npz", allow_pickle=True)
    if str(d["classifier"]) != bb.stamp:
        raise ValueError(f"{split}.npz was made with {d['classifier']}, not {bb.stamp}")
    return d["feats"]


def load_pool(extra_dir, bb: Backbone = CLASSIFIER):
    """Returns clean train feats, clean val feats, and the SAE training pool."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not all((bb.feat_dir / f"{s}.npz").exists() for s in ("train", "val")):
        print("train/val features missing -> extracting")
        EF.extract_splits(device, bb, ("train", "val"))
    tr, va = _split_feats(bb, "train"), _split_feats(bb, "val")
    parts, desc = [tr], [f"{len(tr)} Derm7pt train"]
    if C.SAE["aug_views"]:
        f = bb.feat_dir / "train_aug.npz"
        if not EF.is_fresh(f, EF.aug_stamp(bb)):
            print("train_aug features missing or stale -> extracting")
            EF.extract_train_aug(device, bb)
        parts.append(np.load(f)["feats"])
        desc.append(f"{len(parts[-1])} augmented train views")
    if extra_dir:
        if not Path(extra_dir).is_dir():
            raise FileNotFoundError(f"extra_image_dir not found: {extra_dir}")
        f = bb.feat_dir / "extra.npz"
        if not EF.is_fresh(f, EF.extra_stamp(extra_dir, bb)):
            print(f"extra features missing or stale -> extracting from {extra_dir}")
            EF.extract_extra(device, extra_dir, bb)
        parts.append(np.load(f, allow_pickle=True)["feats"])
        desc.append(f"{len(parts[-1])} extra ({Path(extra_dir).name})")
    pool = np.concatenate(parts)
    print(f"backbone {bb.name} | SAE training pool: " + " + ".join(desc) + f" = {len(pool)}")
    return tr, va, pool


@torch.no_grad()
def evaluate(sae, x, chunk=2048):
    """MSE, FVU, avg active units/image, per-unit fire counts. x is normalised."""
    se, l0, fires = 0.0, 0.0, torch.zeros(sae.enc.out_features, device=x.device)
    for i in range(0, len(x), chunk):
        xb = x[i:i + chunk]
        xh, a = sae(xb)
        se += ((xh - xb) ** 2).sum().item()
        act = a > 0
        l0 += act.sum().item()
        fires += act.sum(0)
    # Data is centred on the training-pool mean, so total variance = sum ||x||^2.
    return {"mse": se / x.numel(), "fvu": se / (x ** 2).sum().item(), "l0": l0 / len(x), "fires": fires}


@torch.no_grad()
def resample_dead(sae, opt, x_pool, dead_idx, gen):
    """Re-initialise dead units towards inputs the SAE reconstructs badly."""
    if len(dead_idx) == 0:
        return
    xh, _ = sae(x_pool)
    err = ((x_pool - xh) ** 2).sum(1)
    pick = torch.multinomial(err ** 2 / (err ** 2).sum(), len(dead_idx), replacement=True, generator=gen)
    r = x_pool[pick] - xh[pick]
    r = r / r.norm(dim=1, keepdim=True).clamp_min(1e-8)
    alive = torch.ones(sae.enc.out_features, dtype=torch.bool, device=x_pool.device)
    alive[dead_idx] = False
    enc_norm = sae.enc.weight[alive].norm(dim=1).mean() if alive.any() else torch.tensor(1.0)
    sae.dec.weight[:, dead_idx] = r.T
    sae.enc.weight[dead_idx] = r * 0.2 * enc_norm
    sae.enc.bias[dead_idx] = 0.0
    # Reset Adam state for the touched entries.
    for p, sl in [(sae.enc.weight, (dead_idx,)), (sae.enc.bias, (dead_idx,)), (sae.dec.weight, (slice(None), dead_idx))]:
        st = opt.state.get(p, {})
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st:
                st[k][sl] = 0.0


def train_one(l1: float, d_hidden: int, data, out_dir, ckpt_dir, verbose=True, bb: Backbone = CLASSIFIER):
    cfg = C.SAE
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, pool = data
    norm = FeatureNorm(pool, cfg["normalize"])
    x_pool = torch.tensor(norm(pool), dtype=torch.float32, device=device)
    x_tr = torch.tensor(norm(tr), dtype=torch.float32, device=device)
    x_va = torch.tensor(norm(va), dtype=torch.float32, device=device)

    sae = SparseAutoencoder(cfg["d_in"], d_hidden).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=cfg["lr"])
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg["seed"])

    log, n_resampled_total = [], 0
    last_resample = int(cfg["epochs"] * cfg["resample_until"])
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        sae.train()
        perm = torch.randperm(len(x_pool), device=device, generator=gen)
        for i in range(0, len(perm), cfg["batch_size"]):
            xb = x_pool[perm[i:i + cfg["batch_size"]]]
            xh, a = sae(xb)
            mse = ((xh - xb) ** 2).mean()
            loss = mse + l1 * a.sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if cfg["unit_norm_decoder"]:
                sae.normalize_decoder()

        sae.eval()
        etr, eva = evaluate(sae, x_tr), evaluate(sae, x_va)
        dead = (etr["fires"] == 0)                      # never fires on Derm7pt train
        n_res = 0
        if cfg["resample_dead"] and epoch % cfg["resample_every"] == 0 and epoch <= last_resample:
            dead_pool = (evaluate(sae, x_pool)["fires"] == 0).nonzero().squeeze(1)
            resample_dead(sae, opt, x_pool, dead_pool, gen)
            n_res = len(dead_pool)
            n_resampled_total += n_res
        log.append({"epoch": epoch, "train_mse": etr["mse"], "train_fvu": etr["fvu"], "train_l0": etr["l0"],
                    "val_mse": eva["mse"], "val_fvu": eva["fvu"], "val_l0": eva["l0"],
                    "dead_train": int(dead.sum()), "resampled": n_res})
        if verbose and (epoch % cfg["log_print_every"] == 0 or epoch == 1):
            r = log[-1]
            print(f"  ep {epoch:5d} | train mse {r['train_mse']:.4f} fvu {r['train_fvu']:.3f} L0 {r['train_l0']:7.1f} "
                  f"| val mse {r['val_mse']:.4f} fvu {r['val_fvu']:.3f} L0 {r['val_l0']:7.1f} "
                  f"| dead {r['dead_train']:4d}{f' | resampled {n_res}' if n_res else ''}")

    # Final numbers (fixed number of epochs; no epoch selection).
    sae.eval()
    etr, eva = evaluate(sae, x_tr), evaluate(sae, x_va)
    fires = etr["fires"].cpu().numpy()
    va_fires = eva["fires"].cpu().numpy()

    # Info only (not used to choose lambda): does the backbone's diagnosis head give the same
    # prediction on reconstructed val features as on the originals? No labels involved.
    clf = bb.load(device)
    with torch.no_grad():
        xh_va = torch.tensor(norm.inverse(sae(x_va)[0].cpu().numpy()), dtype=torch.float32, device=device)
        x_raw = torch.tensor(va, dtype=torch.float32, device=device)
        agree = (bb.head(clf, xh_va).argmax(1) == bb.head(clf, x_raw).argmax(1)).float().mean().item()

    summary = {"d_hidden": d_hidden, "l1": l1, "train_mse": etr["mse"], "train_fvu": etr["fvu"], "val_mse": eva["mse"],
               "val_fvu": eva["fvu"], "train_l0": etr["l0"], "val_l0": eva["l0"],
               "dead_train": int((fires == 0).sum()),
               "rare_train_le2": int(((fires > 0) & (fires <= 2)).sum()),
               "alive_train_dead_val": int(((fires > 0) & (va_fires == 0)).sum()),
               "val_fc_agree_info": agree, "resampled_total": n_resampled_total,
               "minutes": (time.time() - t0) / 60}

    tag = f"d{d_hidden}_l1_{l1:g}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": sae.state_dict(), "d_hidden": d_hidden, "l1": l1, "norm": norm.state(),
                "config": cfg, "pool": out_dir.name, "pool_size": len(pool),
                "classifier": bb.stamp, "backbone": bb.name, "summary": summary}, ckpt_dir / f"sae_{tag}.pt")
    pd.DataFrame(log).to_csv(out_dir / "runs" / f"{tag}_log.csv", index=False)
    return summary


def choose(df: pd.DataFrame):
    """Pre-registered rule: sparsest setting (lowest val L0) with val FVU <= max_val_fvu."""
    ok = df[df.val_fvu <= C.SAE["max_val_fvu"]]
    if ok.empty:
        return None
    return ok.sort_values("val_l0").iloc[0]


def show(df):
    cols = ["d_hidden", "l1", "train_fvu", "val_fvu", "train_l0", "val_l0", "dead_train",
            "rare_train_le2", "alive_train_dead_val", "val_fc_agree_info"]
    return fmt(df[cols].assign(l1=df.l1.map(lambda v: f"{v:g}")))


def finished(ckpt_path, bb, pool_size):
    """Summary of an already-trained setting, or None if it must be (re)trained.
    Reused only if the checkpoint was made with the same SAE config, backbone and pool size."""
    if not ckpt_path.exists():
        return None
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    same = (ck.get("config") == C.SAE and ck.get("classifier") == bb.stamp
            and ck.get("pool_size") == pool_size and "summary" in ck)
    if not same:
        print(f"  {ckpt_path.name} exists but settings differ -> retraining")
        return None
    return ck["summary"]


def sweep(extra_dir, d_list, l1_list, bb: Backbone = CLASSIFIER, resume=False):
    tag = pool_tag(extra_dir)
    out_dir, ckpt_dir = bb.sae_results(tag), bb.sae_ckpts(tag)
    data = load_pool(extra_dir, bb)
    rows = []
    for d in d_list:
        for l1 in l1_list:
            print(f"\n##### d_hidden = {d}, lambda = {l1:g}")
            done = finished(ckpt_dir / f"sae_d{d}_l1_{l1:g}.pt", bb, len(data[2])) if resume else None
            if done is not None:
                print(f"  resume: reusing finished checkpoint (val FVU {done['val_fvu']:.3f}, val L0 {done['val_l0']:.1f})")
                rows.append(done)
                continue
            rows.append(train_one(l1, d, data, out_dir, ckpt_dir, bb=bb))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sweep.csv", index=False)
    print(f"\n##### SWEEP, backbone = {bb.name}, pool = {tag} (final epoch; train = clean Derm7pt train, val = clean Derm7pt val)")
    print(show(df))
    if list(d_list) != list(C.SAE["d_hidden_sweep"]) or list(l1_list) != list(C.SAE["l1_sweep"]):
        print("\nPartial grid (--d-hidden/--l1 given): not applying the selection rule; sae_best.pt untouched.")
        return
    best = choose(df)
    if best is None:
        print(f"\nNo setting reaches val FVU <= {C.SAE['max_val_fvu']}; nothing chosen.")
        return
    src = ckpt_dir / f"sae_d{int(best.d_hidden)}_l1_{best.l1:g}.pt"
    bb.sae_best.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, bb.sae_best)
    with open(out_dir / "chosen.json", "w") as f:
        json.dump({"backbone": bb.name, "pool": tag, "d_hidden": int(best.d_hidden), "l1": float(best.l1),
                   "rule": f"sparsest val L0 with val FVU <= {C.SAE['max_val_fvu']}",
                   "val_fvu": float(best.val_fvu), "val_l0": float(best.val_l0),
                   "source": str(src.relative_to(C.PROJECT_ROOT))}, f, indent=2)
    print(f"\nChosen by rule: d_hidden = {int(best.d_hidden)}, lambda = {best.l1:g} "
          f"(val FVU {best.val_fvu:.3f}, val L0 {best.val_l0:.1f}) -> {bb.sae_best.relative_to(C.PROJECT_ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1", type=float, nargs="+", help="lambda(s); default SAE.l1_sweep")
    ap.add_argument("--d-hidden", type=int, nargs="+", help="dictionary size(s); default SAE.d_hidden_sweep")
    ap.add_argument("--extra-dir", help="unlabelled extra image folder; overrides SAE.extra_image_dir")
    ap.add_argument("--backbone", default="classifier", help='"classifier" (Study 1) or "cbm/<run>"')
    ap.add_argument("--resume", action="store_true",
                    help="reuse settings whose checkpoint exists with identical config/backbone/pool")
    a = ap.parse_args()
    sweep(a.extra_dir or C.SAE["extra_image_dir"],
          a.d_hidden or C.SAE["d_hidden_sweep"], a.l1 or C.SAE["l1_sweep"], get(a.backbone), a.resume)
