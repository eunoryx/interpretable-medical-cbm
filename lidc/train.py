"""LIDC training (VAL only; test never loaded): classifier, joint CBM (lambda grid), independent CBM, 3 seeds;
lambda by mean val score over seeds; true-concept reference; 512-d features for the SAE stages.

    python -m lidc.train            # resumable: finished runs are skipped
"""
import json
import math
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from data import make_loader
from lidc.table import AugViews, CropDS, analysis, build_transform, extra_pool_train
from models import ConceptBottleneck, ResNet18Classifier
from train_classifier import smoothed_pick
from utils import set_seed

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
L = C.LIDC
CFG = L["train"]
CW_CAP = C.CBM_IMPROVE["variants"]["concept_weighted_cap10"]["concept_weight_cap"]
NW = 4
RUNS, CK, FT = L["results"] / "runs", L["ckpts"], L["feats"]


def name_of(mode, lam, seed):
    if mode == "clf":
        return f"classifier_seed{seed}"
    if mode == "independent":
        return f"independent_seed{seed}"
    return f"joint_lam{lam:g}_seed{seed}"


def cidx(df, kept):
    return np.stack([df[k + "_idx"].to_numpy() for k in kept], 1).astype(np.int64)


def onehot(df, kept, vocab):
    return np.concatenate([np.eye(len(vocab[k]))[df[k + "_idx"].to_numpy()] for k in kept], 1)


def dxm(y, p1):
    pred = (p1 >= 0.5).astype(int)
    return {"dx_bal_acc": balanced_accuracy_score(y, pred), "dx_auc": roc_auc_score(y, p1)}


def fit_ref(tr, kept, vocab):
    lr = LogisticRegression(C=C.CBM["indep_C"], class_weight="balanced", max_iter=C.CBM["indep_max_iter"])
    return lr.fit(onehot(tr, kept, vocab), tr.label.to_numpy())


@torch.no_grad()
def evaluate(model, loader, device, amp, lut, mode, kept):
    model.eval()
    ys, ps, cy, cp, cprob = [], [], [], [], []
    for x, y, cid in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x.to(device))
        d = out if mode == "clf" else out[1]
        if mode != "clf":
            cy.append(lut[cid.to(device)].cpu()); cp.append(torch.stack([l.argmax(1) for l in out[0]], 1).cpu())
        ys.append(y); ps.append(d.float().softmax(1)[:, 1].cpu())
    m = dxm(torch.cat(ys).numpy(), torch.cat(ps).numpy())
    if mode != "clf":
        cy, cp = torch.cat(cy).numpy(), torch.cat(cp).numpy()
        cb = {f"c_{k}": balanced_accuracy_score(cy[:, j], cp[:, j]) for j, k in enumerate(kept)}
        m.update(cb); m["concept_bal_acc_mean"] = float(np.mean(list(cb.values())))
        m["score"] = 0.5 * (m["dx_bal_acc"] + m["concept_bal_acc_mean"])
    return m


def train_one(mode, lam, seed):
    name = name_of(mode, lam, seed)
    out, ck = RUNS / name, CK / f"{name}.pt"
    if (out / "result.json").exists() and ck.exists():
        print(f"{name}: done, skipping"); return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True); ck.parent.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = CFG["amp"] and dev == "cuda"
    lab, kept, vocab = analysis()
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    sizes = [len(vocab[k]) for k in kept]
    cnt = np.bincount(tr.label, minlength=2)
    dx_w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=dev)
    lut = torch.as_tensor(cidx(lab, kept)).to(dev)                       # case_id == row index of lab
    assert (lab.case_id.to_numpy() == np.arange(len(lab))).all()
    tl = make_loader(CropDS(tr, build_transform(True)), CFG["batch_size"], NW, shuffle=True, seed=seed)
    vl = make_loader(CropDS(va, build_transform(False)), CFG["batch_size"], NW, seed=seed)
    extra = {}
    if mode == "clf":
        model = ResNet18Classifier(2, pretrained=True).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    else:
        model = ConceptBottleneck(sizes, 2, pretrained=True).to(dev)
        if mode == "independent":
            lr = fit_ref(tr, kept, vocab)
            with torch.no_grad():
                model.dx.weight.copy_(torch.tensor(np.vstack([np.zeros_like(lr.coef_), lr.coef_])))
                model.dx.bias.copy_(torch.tensor([0.0, lr.intercept_[0]]))
            model.dx.requires_grad_(False)
        dx_ids = {id(p) for p in model.dx.parameters()}
        groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in dx_ids], "lr": CFG["lr"]}]
        if mode == "joint":
            groups.append({"params": list(model.dx.parameters()), "lr": C.CBM["dx_lr"]})
        opt = torch.optim.AdamW(groups, weight_decay=CFG["weight_decay"])
        ci = cidx(tr, kept); ces, cw = [], {}
        for j, k in enumerate(sizes):
            c = np.bincount(ci[:, j], minlength=k).astype(np.float64); assert (c > 0).all()
            w = np.minimum(c.sum() / (k * c), CW_CAP); cw[kept[j]] = w.tolist()
            ces.append(nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev)))
        extra["concept_weights"] = cw
    steps = len(tl); total, warm = CFG["epochs"] * steps, CFG["warmup_epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp); ce_dx = nn.CrossEntropyLoss(weight=dx_w)
    tmp = CK / "_tmp" / name; tmp.mkdir(parents=True, exist_ok=True)
    log = []
    for ep in range(1, CFG["epochs"] + 1):
        model.train(); t0, s_l, n = time.time(), 0.0, 0
        for x, y, cid in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                if mode == "clf":
                    loss = ce_dx(model(x).float(), y)
                else:
                    logits, d = model(x); ct = lut[cid.to(dev)]
                    lc = sum(ces[j](l.float(), ct[:, j]) for j, l in enumerate(logits))
                    loss = ce_dx(d.float(), y) + lam * lc if mode == "joint" else lc
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            s_l += loss.item() * len(y); n += len(y)
        m = evaluate(model, vl, dev, amp, lut, mode, kept)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp / f"ep{ep}.pt")
        log.append({"epoch": ep, "train_loss": s_l / n, **m, "sec": time.time() - t0})
    sel = {"clf": "dx_bal_acc", "joint": "score", "independent": "concept_bal_acc_mean"}[mode]
    i, sm_s, sm = smoothed_pick([r[sel] for r in log], CFG["smooth_window"])
    for r, v in zip(log, sm):
        r[f"{sel}_smoothed"], r["picked"] = v, r["epoch"] == i + 1
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    meta = {"mode": mode, "lam": lam, "seed": seed, "epoch": i + 1, "select_metric": sel, "select_smoothed": sm_s,
            "concepts": kept, "vocab": vocab, "concept_sizes": sizes}
    torch.save({"state_dict": torch.load(tmp / f"ep{i + 1}.pt", weights_only=True), **meta}, ck)
    for p in tmp.glob("ep*.pt"):
        p.unlink()
    tmp.rmdir()
    res = {"run": name, **meta, **{k: v for k, v in log[i].items() if k not in ("epoch", "sec", "picked")
                                   and not k.endswith("_smoothed")}, **extra}
    (out / "result.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"{name}: epoch {i + 1} | val dx bal {res['dx_bal_acc']:.3f} auc {res['dx_auc']:.3f}"
          + (f" | concept {res['concept_bal_acc_mean']:.3f}" if mode != "clf" else ""), flush=True)
    return res


def load_backbone(name, dev):
    ck = torch.load(CK / f"{name}.pt", map_location=dev, weights_only=False)
    model = ResNet18Classifier(2, pretrained=False) if ck["mode"] == "clf" else ConceptBottleneck(ck["concept_sizes"], 2, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.eval().to(dev), ck


@torch.no_grad()
def _extract(model, ds, dev):
    F, I = [], []
    for x, _, i in make_loader(ds, C.FEAT["batch_size"], NW):
        F.append(model.features(x.to(dev)).float().cpu()); I.append(i)
    return torch.cat(F).numpy(), torch.cat(I).numpy()


def extract_features(name):
    d = FT / name; d.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_backbone(name, dev)
    stamp = f"{name}/epoch{ck['epoch']}"
    fresh = lambda p: p.exists() and str(np.load(p, allow_pickle=True)["stamp"]) == stamp
    lab, kept, vocab = analysis()
    for part in ("train", "val"):
        df = lab[lab.split == part]
        if not fresh(d / f"{part}.npz"):
            f, ids = _extract(model, CropDS(df, build_transform(False)), dev)
            assert (ids == df.case_id.to_numpy()).all()
            np.savez(d / f"{part}.npz", feats=f, case_id=ids, stamp=stamp)
    if not fresh(d / "train_aug.npz"):
        set_seed(ck["seed"])
        tr = lab[lab.split == "train"]
        f, ids = _extract(model, AugViews(CropDS(tr, build_transform(True)), L["sae_aug_views"]), dev)
        np.savez(d / "train_aug.npz", feats=f, case_id=ids, stamp=stamp)
    if not fresh(d / "extra_train.npz"):
        ex = extra_pool_train()
        f, _ = _extract(model, CropDS(ex, build_transform(False), labelled=False), dev)
        np.savez(d / "extra_train.npz", feats=f, patient_id=ex.patient_id.to_numpy(), stamp=stamp)
    print(f"features: {d}", flush=True)


def main():
    t0 = time.time()
    for s in L["seeds"]:
        train_one("clf", None, s)
        for lam in C.CBM["lambda_sweep"]:
            train_one("joint", lam, s)
        train_one("independent", None, s)
    rows = [json.loads((RUNS / name_of("joint", lam, s) / "result.json").read_text())
            for lam in C.CBM["lambda_sweep"] for s in L["seeds"]]
    sw = pd.DataFrame(rows).groupby("lam").score.agg(["mean", "std"]).reset_index()
    lam = float(sw.loc[sw["mean"].idxmax(), "lam"])
    (RUNS / "chosen_lambda.json").write_text(json.dumps({"lam": lam, "rule": "max mean val score over seeds",
                                                         "sweep": sw.to_dict("records")}, indent=2))
    lab, kept, vocab = analysis()
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    lr = fit_ref(tr, kept, vocab)
    p = lr.predict_proba(onehot(va, kept, vocab))[:, 1]
    (RUNS / "true_concept_reference.json").write_text(json.dumps(dxm(va.label.to_numpy(), p), indent=2, default=float))
    for s in L["seeds"]:
        for n in (name_of("clf", None, s), name_of("joint", lam, s), name_of("independent", None, s)):
            extract_features(n)
    (RUNS / "timing_train.json").write_text(json.dumps({"minutes": (time.time() - t0) / 60}))
    print(f"chosen lambda {lam:g}; ALL LIDC TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
