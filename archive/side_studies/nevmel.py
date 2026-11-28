"""Binary nevus (NEV) vs melanoma (MEL), val only.

    python nevmel.py            # A (post-hoc from 5-class models) + B (train binary models) + tables
    python nevmel.py --tables   # rebuild tables from finished runs

A. Existing 5-class models (Study 1 classifier, joint CBM lambda=0.1, independent CBM; seeds 0-2):
   NEV and MEL val cases only; score = P(MEL) / (P(MEL) + P(NEV)) (other three classes ignored);
   balanced accuracy at 0.5 and AUC. 5-class accuracy (all val) and majority-class accuracies for reference.
B. Binary models trained on NEV/MEL train cases only (official split): ResNet-18 classifier and a joint
   CBM (same 7 concept heads, 27 -> 2 diagnosis layer). Settings in config.NEVMEL.
The test split is never read. Writes results/nevmel/, checkpoints/nevmel/.
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from data import DermDataset, build_transform, load_meta, make_loader
from models import ConceptBottleneck, ResNet18Classifier, load_cbm, load_classifier
from train_classifier import smoothed_pick
from train_cbm import HEADS, SIZES, concept_index, concept_lut
from utils import set_seed

NM = C.NEVMEL
OUT = C.RESULTS_DIR / "nevmel"
CKPT = C.CKPT_DIR / "nevmel"
I_NEV, I_MEL = C.CLASSES.index("NEV"), C.CLASSES.index("MEL")


def splits():
    df = load_meta()
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    return tr, va


def binary(df):
    d = df[df.label_name.isin(NM["classes"])].reset_index(drop=True).copy()
    d["label"] = (d.label_name == "MEL").astype(int)          # 1 = MEL
    return d


def bin_metrics(y, p_mel):
    pred = (p_mel >= NM["threshold"]).astype(int)
    return {"bal_acc": balanced_accuracy_score(y, pred), "auc": roc_auc_score(y, p_mel),
            "sens_MEL": float(pred[y == 1].mean()), "spec_NEV": float(1 - pred[y == 0].mean()),
            "acc": float((pred == y).mean())}


@torch.no_grad()
def logits_of(model, loader, device):
    model.eval()
    out, ys = [], []
    for x, y, _ in loader:
        o = model(x.to(device))
        out.append((o[1] if isinstance(o, tuple) else o).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


# ---------------------------------------------------------------- A: post-hoc from 5-class models
def posthoc():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, va = splits()
    loader = make_loader(DermDataset(va, build_transform(train=False)), 64, C.FEAT["num_workers"])
    models = {"Study 1 classifier (5-class)": (load_classifier, "classifier_lr0.0001_ep12_strong_seed{}.pt"),
              "joint CBM lam=0.1 (5-class)": (load_cbm, "cbm/joint_lam0.1_seed{}.pt"),
              "independent CBM (5-class)": (load_cbm, "cbm/independent_seed{}.pt")}
    rows = []
    for name, (loader_fn, pat) in models.items():
        for s in NM["seeds"]:
            lg, y5 = logits_of(loader_fn(C.CKPT_DIR / pat.format(s), device), loader, device)
            keep = np.isin(y5, [I_NEV, I_MEL])
            p_mel = 1 / (1 + np.exp(-(lg[keep, I_MEL] - lg[keep, I_NEV])))   # = P(MEL)/(P(MEL)+P(NEV))
            yb = (y5[keep] == I_MEL).astype(int)
            rows.append({"part": "A post-hoc", "model": name, "seed": s, "n_val": int(keep.sum()),
                         **bin_metrics(yb, p_mel),
                         "acc_5class_all_val": float((lg.argmax(1) == y5).mean()),
                         "bal_acc_5class_all_val": balanced_accuracy_score(y5, lg.argmax(1))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B: binary training
def train_one(kind, seed):
    name = f"{kind}_seed{seed}"
    out_dir, ckpt_path = OUT / "runs" / name, CKPT / f"{name}.pt"
    if (out_dir / "result.json").exists() and ckpt_path.exists():
        print(f"{name}: done already, skipping")
        return json.loads((out_dir / "result.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    cfg = NM["train"]
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg["amp"] and device == "cuda"
    tr, va = (binary(d) for d in splits())
    counts = np.bincount(tr.label, minlength=2)
    w = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    train_loader = make_loader(DermDataset(tr, build_transform(train=True, aug=cfg["aug"])),
                               cfg["batch_size"], cfg["num_workers"], shuffle=True, seed=seed)
    val_loader = make_loader(DermDataset(va, build_transform(train=False)), cfg["batch_size"], cfg["num_workers"], seed=seed)

    if kind == "classifier":
        model = ResNet18Classifier(2, pretrained=cfg["pretrained"]).to(device)
        groups = [{"params": model.parameters(), "lr": cfg["lr"]}]
    else:
        model = ConceptBottleneck(SIZES, 2, pretrained=cfg["pretrained"]).to(device)
        dx = {id(p) for p in model.dx.parameters()}
        groups = [{"params": [p for p in model.parameters() if id(p) not in dx], "lr": cfg["lr"]},
                  {"params": list(model.dx.parameters()), "lr": NM["cbm_dx_lr"]}]
        lut = concept_lut([tr, va], device)
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps = len(train_loader)
    total, warm = cfg["epochs"] * steps, cfg["warmup_epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ce_dx, ce = nn.CrossEntropyLoss(weight=w), nn.CrossEntropyLoss()

    log, states = [], []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for x, y, cn in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                if kind == "classifier":
                    loss = ce_dx(model(x).float(), y)
                else:
                    cl, d = model(x)
                    ct = lut[cn.to(device)]
                    loss = ce_dx(d.float(), y) + NM["cbm_lambda"] * sum(ce(l.float(), ct[:, j]) for j, l in enumerate(cl))
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item() * len(y); n += len(y)
        lg, y = logits_of(model, val_loader, device)
        p_mel = torch.softmax(torch.tensor(lg), 1)[:, 1].numpy()
        m = bin_metrics(y, p_mel)
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        log.append({"epoch": epoch, "train_loss": run / n, **{f"val_{k}": v for k, v in m.items()}, "sec": time.time() - t0})
        print(f"{name} ep {epoch:2d} | loss {run / n:.3f} | val bal {m['bal_acc']:.3f} auc {m['auc']:.3f} | {time.time() - t0:.0f}s")

    i, sm_score, sm = smoothed_pick([r["val_bal_acc"] for r in log], cfg["smooth_window"])
    for r, v in zip(log, sm):
        r["val_bal_acc_smoothed"], r["picked"] = v, r["epoch"] == i + 1
    pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)
    extra = {}
    if kind == "cbm":
        model.load_state_dict(states[i])
        model.eval()
        cy, cp = [], []
        with torch.no_grad():
            for x, _, cn in val_loader:
                cl, _ = model(x.to(device))
                cy.append(lut[cn.to(device)].cpu()); cp.append(torch.stack([l.argmax(1) for l in cl], 1).cpu())
        cy, cp = torch.cat(cy).numpy(), torch.cat(cp).numpy()
        extra = {f"c_{h}": balanced_accuracy_score(cy[:, j], cp[:, j]) for j, h in enumerate(HEADS)}
        extra["concept_bal_acc_mean"] = float(np.mean(list(extra.values())))
    torch.save({"state_dict": states[i], "classes": NM["classes"], "kind": kind, "seed": seed, "epoch": i + 1,
                "concept_sizes": SIZES if kind == "cbm" else None, "config": cfg,
                "cbm_lambda": NM["cbm_lambda"] if kind == "cbm" else None}, ckpt_path)
    res = {"part": "B binary-trained", "model": "binary ResNet-18 classifier" if kind == "classifier" else "binary joint CBM lam=0.1",
           "seed": seed, "epoch": i + 1, "n_val": len(va), "val_bal_acc_smoothed": sm_score,
           **{k[4:]: v for k, v in log[i].items() if k.startswith("val_") and k != "val_bal_acc_smoothed"}, **extra}
    (out_dir / "result.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"{name}: picked epoch {i + 1} | val bal {res['bal_acc']:.3f} auc {res['auc']:.3f}")
    return res


# ---------------------------------------------------------------- tables
def ms(d, c):
    return f"{d[c].mean():.3f} ± {d[c].std():.3f}"


def tables(a, b):
    _, va = splits()
    vb = binary(va)
    rows = []
    for df in (a, b):
        for model, d in df.groupby("model", sort=False):
            r = {"part": d.part.iloc[0], "model": model, "n_val": int(d.n_val.iloc[0]),
                 "bal_acc@0.5": ms(d, "bal_acc"), "AUC": ms(d, "auc"),
                 "sens_MEL": ms(d, "sens_MEL"), "spec_NEV": ms(d, "spec_NEV")}
            if "acc_5class_all_val" in d:
                r["5-class acc (all val)"] = ms(d, "acc_5class_all_val")
            if "concept_bal_acc_mean" in d and d.concept_bal_acc_mean.notna().all():
                r["mean concept bal_acc"] = ms(d, "concept_bal_acc_mean")
            rows.append(r)
    t = pd.DataFrame(rows)
    ref = {"NEV/MEL val majority (all NEV): accuracy": float((vb.label == 0).mean()),
           "NEV/MEL val majority: balanced accuracy": 0.5,
           "5-class val majority (all NEV): accuracy": float((va.label_name == "NEV").mean())}
    t.to_csv(OUT / "nevmel_val.csv", index=False)
    (OUT / "reference.json").write_text(json.dumps(ref, indent=2))
    print("\n##### NEV vs MEL, VAL (n=%d: %d NEV, %d MEL), mean ± std over seeds %s; test not read"
          % (len(vb), (vb.label == 0).sum(), (vb.label == 1).sum(), NM["seeds"]))
    print(t.fillna("-").to_string(index=False))
    for k, v in ref.items():
        print(f"  {k}: {v:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.tables:
        A = pd.read_csv(OUT / "posthoc_runs.csv")
    else:
        A = posthoc()
        A.to_csv(OUT / "posthoc_runs.csv", index=False)
        for s in NM["seeds"]:
            for kind in ("classifier", "cbm"):
                train_one(kind, s)
    B = pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*/result.json"))])
    B = B.sort_values(["model", "seed"], ascending=[False, True])
    B.to_csv(OUT / "binary_runs.csv", index=False)
    tables(A, B)


if __name__ == "__main__":
    main()
