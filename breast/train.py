"""BrEaST per-fold training: ResNet-18 classifier, joint CBM (lambda sweep), independent CBM, the
true-concept reference and the linear-probe baseline. Inner train / inner val only; the outer test fold
is never loaded here.

    python -m breast.train --repeat 0 --fold 0          # one fold (finished runs are skipped -> resumable)
    python -m breast.train --repeat 0 --fold 0 --features   # + 512-d features for the SAE stages

Settings = Derm7pt CLF (lr 1e-4, 12 epochs, 1 warm-up epoch, cosine, AdamW wd 1e-4, batch 32, AMP,
class-weighted CE, epoch = centre of the best centred 3-epoch moving average on inner val) and CBM
(dx_lr 1e-2, lambda sweep, concept heads class-weighted with weights capped at 10, score rule).
"""
import argparse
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
from breast.data import AugViews, BreastDataset, UnlabelledImages, build_transform, busbra_images
from breast.meta import HEADS, SIZES, concept_index, fold_parts, onehot
from data import make_loader
from models import ConceptBottleneck, ResNet18Classifier
from train_classifier import smoothed_pick
from utils import set_seed

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
B = C.BREAST
CFG = B["train"]     # = CLF with epochs=30 (config.BREAST["train"])
CW_CAP = C.CBM_IMPROVE["variants"]["concept_weighted_cap10"]["concept_weight_cap"]     # 10
NW = 2


def tag(r, f):
    return f"r{r}f{f}"


def guard_marker_rule():
    if B["marker_rule"] is None:
        raise SystemExit("config.BREAST['marker_rule'] not set")


def training_parts(r, f):
    """inner_train and inner_val only. The outer test fold is not returned."""
    p = fold_parts(r, f)
    tr, va = p["inner_train"], p["inner_val"]
    for d in (tr, va):
        d["image_path"] = d["image"].map(lambda s: str(B["root"] / s))
    assert not set(tr.case_id) & set(va.case_id)
    return tr, va


def dx_metrics(y, p1):
    pred = (p1 >= 0.5).astype(int)
    return {"dx_bal_acc": balanced_accuracy_score(y, pred),
            "dx_auc": roc_auc_score(y, p1) if len(set(y)) == 2 else float("nan"),
            "recall_benign": float((pred[y == 0] == 0).mean()), "recall_malignant": float((pred[y == 1] == 1).mean())}


def concept_metrics(cy, cp):
    cb = {f"c_{h}": balanced_accuracy_score(cy[:, j], cp[:, j]) for j, h in enumerate(HEADS)}
    return {**cb, "concept_bal_acc_mean": float(np.mean(list(cb.values())))}


def sched_for(opt, steps):
    total, warm = CFG["epochs"] * steps, CFG["warmup_epochs"] * steps
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))


# ---------------------------------------------------------------- one training run
def train_one(r, f, mode, lam=None):
    """mode: clf | joint | independent."""
    name = "classifier" if mode == "clf" else ("independent" if mode == "independent" else f"joint_lam{lam:g}")
    out = B["results"] / "runs" / tag(r, f) / name
    ck = B["ckpts"] / tag(r, f) / f"{name}.pt"
    if (out / "result.json").exists() and ck.exists():
        print(f"{tag(r, f)} {name}: done already, skipping")
        return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    ck.parent.mkdir(parents=True, exist_ok=True)

    seed = r
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = CFG["amp"] and device == "cuda"
    tr, va = training_parts(r, f)
    ytr = tr.label.to_numpy()
    cnt = np.bincount(ytr, minlength=2)
    dx_w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=device)
    lut = torch.full((int(max(tr.case_id.max(), va.case_id.max())) + 1, len(HEADS)), -1, dtype=torch.long)
    for d in (tr, va):
        lut[torch.as_tensor(d.case_id.to_numpy())] = torch.as_tensor(concept_index(d))
    lut = lut.to(device)

    tl = make_loader(BreastDataset(tr, build_transform(True)), CFG["batch_size"], NW, shuffle=True, seed=seed)
    vl = make_loader(BreastDataset(va, build_transform(False)), CFG["batch_size"], NW, seed=seed)

    extra = {}
    if mode == "clf":
        model = ResNet18Classifier(2, pretrained=True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
        ces = None
    else:
        model = ConceptBottleneck(SIZES, 2, pretrained=True).to(device)
        if mode == "independent":
            lr = fit_true_concept_dx(tr)
            with torch.no_grad():
                W, b = lr.coef_, lr.intercept_
                # binary LR -> 2-logit form [0, w.x + b] (softmax/argmax identical to sigmoid(w.x + b))
                model.dx.weight.copy_(torch.tensor(np.vstack([np.zeros_like(W), W])))
                model.dx.bias.copy_(torch.tensor([0.0, b[0]]))
            model.dx.requires_grad_(False)
        dx_ids = {id(p) for p in model.dx.parameters()}
        groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in dx_ids], "lr": CFG["lr"]}]
        if mode == "joint":
            groups.append({"params": list(model.dx.parameters()), "lr": C.CBM["dx_lr"]})
        opt = torch.optim.AdamW(groups, weight_decay=CFG["weight_decay"])
        cidx = concept_index(tr)
        ces, cw = [], {}
        for j, k in enumerate(SIZES):
            c = np.bincount(cidx[:, j], minlength=k).astype(np.float64)
            assert (c > 0).all(), f"{HEADS[j]}: value with no inner-train cases"
            w = np.minimum(c.sum() / (k * c), CW_CAP)
            cw[HEADS[j]] = w.tolist()
            ces.append(nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device)))
        extra["concept_weights"] = cw
    sched = sched_for(opt, len(tl))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ce_dx = nn.CrossEntropyLoss(weight=dx_w)

    log, states = [], []
    for ep in range(1, CFG["epochs"] + 1):
        model.train()
        t0, s_l, n = time.time(), 0.0, 0
        for x, y, cid in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                if mode == "clf":
                    loss = ce_dx(model(x).float(), y)
                else:
                    logits, d = model(x)
                    ct = lut[cid.to(device)]
                    lc = sum(ces[j](l.float(), ct[:, j]) for j, l in enumerate(logits))
                    loss = ce_dx(d.float(), y) + lam * lc if mode == "joint" else lc
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            s_l += loss.item() * len(y); n += len(y)
        m = evaluate(model, vl, device, amp, lut, mode)
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        log.append({"epoch": ep, "train_loss": s_l / n, **m, "sec": time.time() - t0})
        print(f"{tag(r, f)} {name} ep {ep:2d} | loss {s_l / n:.3f} | val dx bal {m['dx_bal_acc']:.3f}"
              + (f" concept {m['concept_bal_acc_mean']:.3f} score {m['score']:.3f}" if mode != "clf" else "")
              + f" | {time.time() - t0:.0f}s")
    sel = {"clf": "dx_bal_acc", "joint": "score", "independent": "concept_bal_acc_mean"}[mode]
    i, sm_score, sm = smoothed_pick([r_[sel] for r_ in log], CFG["smooth_window"])
    for r_, v in zip(log, sm):
        r_[f"{sel}_smoothed"], r_["picked"] = v, r_["epoch"] == i + 1
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    meta = {"mode": mode, "lam": lam, "seed": seed, "epochs_total": CFG["epochs"], "repeat": r, "fold": f, "epoch": i + 1,
            "select_metric": sel, "select_smoothed": sm_score}
    torch.save({"state_dict": states[i], "classes": B["classes"], "concept_sizes": SIZES, "heads": HEADS,
                "concepts": B["concepts"], **meta}, ck)
    res = {"run": name, **meta, **{k: v for k, v in log[i].items() if k not in ("epoch", "sec", "picked")
                                   and not k.endswith("_smoothed")}, **extra}
    (out / "result.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"{tag(r, f)} {name}: picked epoch {i + 1} ({sel} smoothed {sm_score:.3f}) | val dx bal {res['dx_bal_acc']:.3f}")
    return res


@torch.no_grad()
def evaluate(model, loader, device, amp, lut, mode):
    model.eval()
    ys, p1, cy, cp = [], [], [], []
    for x, y, cid in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x.to(device))
        if mode == "clf":
            d = out
        else:
            logits, d = out
            cy.append(lut[cid.to(device)].cpu()); cp.append(torch.stack([l.argmax(1) for l in logits], 1).cpu())
        ys.append(y); p1.append(d.float().softmax(1)[:, 1].cpu())
    m = dx_metrics(torch.cat(ys).numpy(), torch.cat(p1).numpy())
    if mode != "clf":
        m.update(concept_metrics(torch.cat(cy).numpy(), torch.cat(cp).numpy()))
        m["score"] = 0.5 * (m["dx_bal_acc"] + m["concept_bal_acc_mean"])
    return m


def fit_true_concept_dx(tr):
    lr = LogisticRegression(C=C.CBM["indep_C"], class_weight="balanced", max_iter=C.CBM["indep_max_iter"])
    lr.fit(onehot(concept_index(tr)), tr.label.to_numpy())
    return lr


def true_concept_reference(r, f):
    """Diagnosis layer on the TRUE concept labels (25 one-hot inputs), fit on inner train, scored on inner val."""
    tr, va = training_parts(r, f)
    lr = fit_true_concept_dx(tr)
    p = lr.predict_proba(onehot(concept_index(va)))[:, 1]
    res = {"repeat": r, "fold": f, **dx_metrics(va.label.to_numpy(), p),
           "train_bal_acc": balanced_accuracy_score(tr.label, lr.predict(onehot(concept_index(tr))))}
    d = B["results"] / "runs" / tag(r, f)
    d.mkdir(parents=True, exist_ok=True)
    (d / "true_concept_reference.json").write_text(json.dumps(res, indent=2, default=float))
    return res


# ---------------------------------------------------------------- features (for SAE / probes)
@torch.no_grad()
def _extract(model, ds, device):
    loader = make_loader(ds, C.FEAT["batch_size"], NW)
    F, I = [], []
    for x, _, i in loader:
        F.append(model.features(x.to(device)).float().cpu()); I.append(i)
    return torch.cat(F).numpy(), torch.cat(I).numpy()


def load_backbone(r, f, name, device):
    ck = torch.load(B["ckpts"] / tag(r, f) / f"{name}.pt", map_location=device, weights_only=False)
    model = ResNet18Classifier(2, pretrained=False) if ck["mode"] == "clf" else ConceptBottleneck(SIZES, 2, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.eval().to(device), ck


def extract_features(r, f, name, busbra_keep=None):
    """inner_train (clean), inner_val (clean), inner_train x aug_views (train augmentation), BUS-BRA (clean)."""
    d = B["feats"] / tag(r, f) / name
    d.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_backbone(r, f, name, device)
    stamp = f"{tag(r, f)}/{name}/epoch{ck['epoch']}"
    tr, va = training_parts(r, f)
    for part, df in (("inner_train", tr), ("inner_val", va)):
        p = d / f"{part}.npz"
        if p.exists() and str(np.load(p, allow_pickle=True)["stamp"]) == stamp:
            continue
        feats, ids = _extract(model, BreastDataset(df, build_transform(False)), device)
        assert (ids == df.case_id.to_numpy()).all()
        np.savez(p, feats=feats, case_id=ids, stamp=stamp)
    p = d / "inner_train_aug.npz"
    k = C.SAE["aug_views"]
    if not (p.exists() and str(np.load(p, allow_pickle=True)["stamp"]) == stamp):
        set_seed(r)
        feats, ids = _extract(model, AugViews(BreastDataset(tr, build_transform(True)), k), device)
        np.savez(p, feats=feats, case_id=ids, stamp=stamp, k=k)
    p = d / "busbra.npz"
    if not (p.exists() and str(np.load(p, allow_pickle=True)["stamp"]) == stamp):
        paths = busbra_images() if busbra_keep is None else busbra_keep
        feats, _ = _extract(model, UnlabelledImages(paths, build_transform(False)), device)
        np.savez(p, feats=feats, paths=np.array([str(x) for x in paths]), stamp=stamp)
    print(f"{tag(r, f)} {name}: features -> {d}")


# ---------------------------------------------------------------- fold driver
def run_fold(r, f, features=False):
    guard_marker_rule()
    rows = [train_one(r, f, "clf")]
    joint = [train_one(r, f, "joint", lam) for lam in C.CBM["lambda_sweep"]]
    rows += joint
    rows.append(train_one(r, f, "independent"))
    best = max(joint, key=lambda x: x["score"])        # lambda by inner-val score at the picked epoch
    chosen = {"lam": best["lam"], "rule": "max inner-val score (0.5*(dx bal_acc + mean concept bal_acc)) "
                                          "at the picked epoch", "scores": {j["lam"]: j["score"] for j in joint}}
    (B["results"] / "runs" / tag(r, f) / "chosen_lambda.json").write_text(json.dumps(chosen, indent=2))
    ref = true_concept_reference(r, f)
    print(f"\n{tag(r, f)}: chosen lambda {best['lam']:g}; true-concept reference inner-val bal acc {ref['dx_bal_acc']:.3f}")
    if features:
        from breast.dupcheck import busbra_pool
        keep = busbra_pool()
        for name in ("classifier", f"joint_lam{best['lam']:g}", "independent"):
            extract_features(r, f, name, keep)
    return rows, chosen, ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--features", action="store_true")
    a = ap.parse_args()
    run_fold(a.repeat, a.fold, a.features)
