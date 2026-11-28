"""BiomedCLIP image backbone: 5-class classifier and binary NEV/MEL classifier, settings A/B/C x 3 seeds.
Val only; the test split is never read. Settings, switching rule and noise rule: config.BIOMEDCLIP.

    python train_biomedclip.py            # train missing runs (restartable: finished runs are skipped)
    python train_biomedclip.py --tables   # tables + switching decision only

Identical to the ResNet-18 runs (train_classifier.train_run / nevmel.train_one Part B) except: backbone,
BiomedCLIP normalisation, separate head/backbone lrs, and per-epoch weights kept on disk instead of RAM
(only trainable tensors; frozen ones equal the pinned checkpoint). Epoch = centre of the best 3-epoch
moving average of val balanced accuracy. Eval as in the ResNet scripts: 5-class with autocast, binary in fp32.

Writes checkpoints/biomedclip/<task>_<setting>_seed<s>.pt (trainable tensors only) and results/biomedclip/.
"""
import argparse
import json
import math
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config as C
from data import DermDataset, build_transform, class_counts, load_meta, make_loader
from models import BiomedCLIPClassifier
from nevmel import bin_metrics, binary, logits_of
from train_classifier import smoothed_pick
from utils import classification_metrics, set_seed

B = C.BIOMEDCLIP
CLF = C.CLF
OUT = C.RESULTS_DIR / "biomedclip"
CKPT = C.CKPT_DIR / "biomedclip"
TASKS = ("clf5", "nevmel")


def data(task):
    df = load_meta()
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    if task == "nevmel":
        tr, va = binary(tr), binary(va)
    return tr, va


@torch.no_grad()
def evaluate(task, model, loader, device, amp):
    if task == "nevmel":                                  # as nevmel.train_one: fp32, P(MEL) = softmax[:, 1]
        lg, y = logits_of(model, loader, device)
        return bin_metrics(y, torch.softmax(torch.tensor(lg), 1)[:, 1].numpy())
    model.eval()
    ys, ps = [], []
    for x, y, _ in loader:                                # as train_classifier.predict: autocast
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            ps.append(model(x.to(device, non_blocking=True)).argmax(1).cpu())
        ys.append(y)
    m = classification_metrics(torch.cat(ys).numpy(), torch.cat(ps).numpy())
    return {"bal_acc": m["bal_acc"], "acc": m["acc"], **{f"recall_{c}": m[f"recall_{c}"] for c in C.CLASSES}}


def trainable_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keep}


def train_one(task, setting, seed):
    name = f"{task}_{setting}_seed{seed}"
    out_dir, ckpt_path = OUT / "runs" / name, CKPT / f"{name}.pt"
    if (out_dir / "result.json").exists() and ckpt_path.exists():
        print(f"{name}: done already, skipping")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    tmp = CKPT / "_tmp" / name
    shutil.rmtree(tmp, ignore_errors=True)               # an interrupted run is redone from epoch 1
    tmp.mkdir(parents=True)

    s, cfg = B["settings"][setting], CLF
    set_seed(seed)
    device = "cuda"
    amp = cfg["amp"]
    tr, va = data(task)
    n_cls = len(C.CLASSES) if task == "clf5" else 2
    counts = class_counts(tr["label"]) if task == "clf5" else np.bincount(tr.label, minlength=2)
    w = torch.tensor(counts.sum() / (n_cls * counts), dtype=torch.float32, device=device)
    ms = (B["mean"], B["std"])
    train_loader = make_loader(DermDataset(tr, build_transform(train=True, aug=cfg["aug"], mean_std=ms)),
                               B["batch_size"], cfg["num_workers"], shuffle=True, seed=seed)
    val_loader = make_loader(DermDataset(va, build_transform(train=False, mean_std=ms)),
                             B["batch_size"], cfg["num_workers"], seed=seed)

    model = BiomedCLIPClassifier(n_cls).to(device)
    model.set_trainable(s["unfreeze_last_blocks"], s["train_proj"])
    model.trunk.set_grad_checkpointing(B["grad_checkpointing"])
    groups = [{"params": list(model.fc.parameters()), "lr": s["head_lr"]}]
    if model.backbone_params():
        groups.append({"params": model.backbone_params(), "lr": s["backbone_lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps = len(train_loader)
    total, warm = cfg["epochs"] * steps, cfg["warmup_epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg["label_smoothing"])
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    log = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = crit(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item() * len(y); n += len(y)
        m = evaluate(task, model, val_loader, device, amp)
        torch.save(trainable_state(model), tmp / f"ep{epoch}.pt")
        log.append({"epoch": epoch, "train_loss": run / n, **{f"val_{k}": v for k, v in m.items()}, "sec": time.time() - t0})
        extra = f" auc {m['auc']:.3f}" if task == "nevmel" else ""
        print(f"{name} ep {epoch:2d} | loss {run / n:.3f} | val bal {m['bal_acc']:.3f}{extra} | {time.time() - t0:.0f}s",
              flush=True)

    i, sm_score, sm = smoothed_pick([r["val_bal_acc"] for r in log], cfg["smooth_window"])
    for r, v in zip(log, sm):
        r["val_bal_acc_smoothed"], r["picked"] = v, r["epoch"] == i + 1
    pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)
    state = torch.load(tmp / f"ep{i + 1}.pt", weights_only=True)
    torch.save({"trainable_state": state, "task": task, "setting": setting, "setting_cfg": s, "seed": seed,
                "epoch": i + 1, "classes": C.CLASSES if task == "clf5" else C.NEVMEL["classes"],
                "base": f"{B['hf_repo']}@{B['revision']}", "config": cfg}, ckpt_path)
    shutil.rmtree(tmp)
    res = {"task": task, "setting": setting, "seed": seed, "epoch": i + 1, "n_val": len(va),
           "trainable_params": n_train, "val_bal_acc_smoothed": sm_score,
           **{k[4:]: v for k, v in log[i].items() if k.startswith("val_") and k != "val_bal_acc_smoothed"}}
    (out_dir / "result.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"{name}: picked epoch {i + 1} (smoothed {sm_score:.3f}) | val bal {res['bal_acc']:.3f}", flush=True)


# ---------------------------------------------------------------- tables + switching rule
def reference():
    r5 = pd.read_csv(C.RESULTS_DIR / "classifier" / "final_seeds.csv")
    rb = pd.read_csv(C.RESULTS_DIR / "nevmel" / "binary_runs.csv")
    rb = rb[rb.model == "binary ResNet-18 classifier"]
    return {"clf5_bal_acc": r5.val_bal_acc.to_numpy(), "nevmel_bal_acc": rb.bal_acc.to_numpy(),
            "nevmel_auc": rb.auc.to_numpy()}


def compare(x, ref):
    d = x.mean() - ref.mean()
    se = math.sqrt(x.var(ddof=1) / len(x) + ref.var(ddof=1) / len(ref))
    beyond = abs(d) > B["noise_k"] * se
    apart = x.min() > ref.max() or x.max() < ref.min()
    return d, beyond, apart


def tables():
    runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*/result.json"))])
    runs.to_csv(OUT / "runs.csv", index=False)
    ref = reference()
    for k, v in B["reference"].items():
        assert abs(ref[k].mean() - v) < 5e-4, f"reference {k} {ref[k].mean():.4f} != config {v}"
    metric_src = {"clf5_bal_acc": ("clf5", "bal_acc"), "nevmel_bal_acc": ("nevmel", "bal_acc"),
                  "nevmel_auc": ("nevmel", "auc")}
    rows, vals = [], {}
    for metric, (task, col) in metric_src.items():
        r = ref[metric]
        row = {"metric": metric, "ResNet-18": f"{r.mean():.3f} ± {r.std(ddof=1):.3f}"}
        for st in B["settings"]:
            x = runs[(runs.task == task) & (runs.setting == st)].sort_values("seed")[col].to_numpy()
            if len(x) < len(B["seeds"]):
                row[st] = f"({len(x)}/{len(B['seeds'])} seeds)"
                continue
            d, beyond, apart = compare(x, r)
            vals[(st, metric)] = (x.mean(), d, beyond)
            row[st] = f"{x.mean():.3f} ± {x.std(ddof=1):.3f} ({d:+.3f})" + (" *" if beyond else "") + (" †" if apart else "")
        rows.append(row)
    for task in TASKS:
        row = {"metric": f"{task} picked epoch", "ResNet-18": ""}
        for st in B["settings"]:
            e = runs[(runs.task == task) & (runs.setting == st)].epoch
            row[st] = " ".join(str(v) for v in e) if len(e) else ""
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparison_val.csv", index=False)

    print("##### BiomedCLIP vs ResNet-18, VAL, mean ± std over seeds", B["seeds"], "(delta vs ResNet-18); test not read")
    print(f"* = |delta| > {B['noise_k']} x sqrt(sd_a^2/3 + sd_b^2/3);  † = 3-seed ranges do not overlap")
    print(table.to_string(index=False))

    sw = B["switch_metrics"]
    done = [st for st in B["settings"] if all((st, m) in vals for m in sw)]
    if len(done) < len(B["settings"]):
        print("\nswitching decision: waiting for all settings")
        return
    avg = {st: np.mean([vals[(st, m)][0] for m in sw]) for st in done}
    win = max(avg, key=avg.get)
    beats = {m: vals[(win, m)][1] > 0 and vals[(win, m)][2] for m in sw}
    decision = ("SWITCH to BiomedCLIP" if all(beats.values()) else
                "KEEP ResNet-18; report BiomedCLIP as an additional result")
    dec = {"average_of_primary_means": avg, "winner": win, "winner_beats_beyond_noise": beats, "decision": decision,
           "note": "winner picked on val among 3 settings -> its val numbers are slightly optimistic"}
    (OUT / "decision.json").write_text(json.dumps(dec, indent=2, default=float))
    print("\naverage of the two primary metrics:", {k: round(v, 3) for k, v in avg.items()})
    print(f"winner: {win} | beats ResNet-18 beyond seed noise: {beats} -> {decision}")
    print("(the winner is a val selection among 3 settings, so its val numbers are slightly optimistic)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.tables:
        for setting in B["settings"]:
            for task in TASKS:
                for seed in B["seeds"]:
                    train_one(task, setting, seed)
    tables()


if __name__ == "__main__":
    main()
