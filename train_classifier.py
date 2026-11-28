"""Study 1, step 1: ResNet-18 diagnosis classifier on Derm7pt dermoscopic images.

    python train_classifier.py            # one run with config.CLF and config.SEED
    python train_classifier.py --final    # evaluate checkpoints/classifier_best.pt on test (once, at the end)

Tuning over settings and seeds lives in tune_classifier.py and calls train_run().
"""
import argparse
import copy
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config as C
from data import DermDataset, balanced_sampler, build_transform, class_counts, load_meta, make_loader
from models import ResNet18Classifier, load_classifier
from utils import classification_metrics, confusion_table, fmt, per_class_table, set_seed


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    ys, ps, losses = [], [], []
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
        losses.append(nn.functional.cross_entropy(logits.float(), y, reduction="sum").item())
        ys.append(y.cpu())
        ps.append(logits.argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return y, p, sum(losses) / len(y)


def report(split, y, p, out_prefix, verbose=True):
    m = classification_metrics(y, p)
    pc = per_class_table(m, y)
    cm = confusion_table(m["confusion"])
    if verbose:
        print(f"\n=== {split}: balanced accuracy {m['bal_acc']:.3f} | accuracy {m['acc']:.3f}")
        print(fmt(pc))
        print(cm.to_string())
    pc.to_csv(f"{out_prefix}_per_class.csv", index=False)
    cm.to_csv(f"{out_prefix}_confusion.csv")
    return m


def smoothed_pick(scores, window):
    """Centred moving average; only epochs with a full window are candidates.
    Returns (0-based epoch index, smoothed score, smoothed series)."""
    s = np.asarray(scores, dtype=float)
    h = window // 2
    sm = np.full_like(s, np.nan)
    for i in range(h, len(s) - h):
        sm[i] = s[i - h:i + h + 1].mean()
    i = int(np.nanargmax(sm))
    return i, float(sm[i]), sm


def train_run(cfg: dict, seed: int, ckpt_path, out_dir, verbose=True) -> dict:
    """Train one model; keep the epoch at the centre of the best smoothed val window."""
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg["amp"] and device == "cuda"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_meta()
    tr, va = df[df.split == "train"], df[df.split == "val"]
    counts = class_counts(tr["label"])

    train_ds = DermDataset(tr, build_transform(train=True, aug=cfg["aug"]))
    val_ds = DermDataset(va, build_transform(train=False))
    if cfg["imbalance"] == "weighted_sampler":
        train_loader = make_loader(train_ds, cfg["batch_size"], cfg["num_workers"],
                                   sampler=balanced_sampler(tr["label"], seed), seed=seed)
        class_w = None
    elif cfg["imbalance"] == "weighted_loss":
        train_loader = make_loader(train_ds, cfg["batch_size"], cfg["num_workers"], shuffle=True, seed=seed)
        w = counts.sum() / (len(counts) * counts)          # sklearn "balanced" weights
        class_w = torch.tensor(w, dtype=torch.float32, device=device)
    else:
        raise ValueError(cfg["imbalance"])
    val_loader = make_loader(val_ds, cfg["batch_size"], cfg["num_workers"], seed=seed)

    model = ResNet18Classifier(len(C.CLASSES), pretrained=cfg["pretrained"]).to(device)
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=cfg["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_loader)
    total, warm = cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    log, states = [], []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(y)
            n += len(y)

        y, p, val_loss = predict(model, val_loader, device, amp)
        m = classification_metrics(y, p)
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        log.append({"epoch": epoch, "train_loss": run_loss / n, "val_loss": val_loss,
                    "val_bal_acc": m["bal_acc"], "val_acc": m["acc"],
                    **{f"val_recall_{c}": m[f"recall_{c}"] for c in C.CLASSES},
                    "sec": time.time() - t0})
        if verbose:
            rec = " ".join(f"{c}={m[f'recall_{c}']:.2f}" for c in C.CLASSES)
            print(f"ep {epoch:3d} | train {run_loss / n:.3f} | val loss {val_loss:.3f} "
                  f"| val bal_acc {m['bal_acc']:.3f} | {rec} | {time.time() - t0:.0f}s")

    i, sm_score, sm = smoothed_pick([r["val_bal_acc"] for r in log], cfg["smooth_window"])
    for r, v in zip(log, sm):
        r["val_bal_acc_smoothed"] = v
        r["picked"] = r["epoch"] == i + 1
    pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)
    with open(out_dir / "config_used.json", "w") as f:
        json.dump({"CLF": cfg, "AUG": C.AUGS[cfg["aug"]], "seed": seed}, f, indent=2, default=str)

    model.load_state_dict(states[i])
    torch.save({"state_dict": states[i], "classes": C.CLASSES, "epoch": i + 1,
                "val_bal_acc": log[i]["val_bal_acc"], "val_bal_acc_smoothed": sm_score,
                "config": cfg, "seed": seed}, ckpt_path)
    y, p, _ = predict(model, val_loader, device, amp)
    if verbose:
        print(f"\nPicked epoch {i + 1} (centre of best {cfg['smooth_window']}-epoch window, "
              f"smoothed val bal_acc {sm_score:.3f})")
    m = report("VAL (picked epoch)", y, p, out_dir / "val", verbose=verbose)
    return {"seed": seed, "epoch": i + 1, "val_bal_acc_smoothed": sm_score,
            "val_bal_acc": m["bal_acc"], "val_acc": m["acc"],
            **{f"recall_{c}": m[f"recall_{c}"] for c in C.CLASSES}}


def final_test():
    """Run once at the very end. Nothing here feeds back into any choice."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = C.RESULTS_DIR / "classifier"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_meta()
    te = df[df.split == "test"]
    loader = make_loader(DermDataset(te, build_transform(train=False)),
                         C.CLF["batch_size"], C.CLF["num_workers"])
    model = load_classifier(C.CKPT_DIR / C.CLF["ckpt_name"], device)
    y, p, _ = predict(model, loader, device, C.CLF["amp"] and device == "cuda")
    m = report("TEST", y, p, out_dir / "test")
    pd.DataFrame([{"split": "test", "bal_acc": m["bal_acc"], "acc": m["acc"]}]) \
        .to_csv(out_dir / "test_summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="evaluate saved checkpoint on test")
    args = ap.parse_args()
    if args.final:
        final_test()
    else:
        train_run(C.CLF, C.SEED, C.CKPT_DIR / C.CLF["ckpt_name"], C.RESULTS_DIR / "classifier" / "single_run")
