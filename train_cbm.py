"""Study 2: concept bottleneck model (CBM) on Derm7pt, val only.

    python train_cbm.py            # joint lambda sweep x seeds + independent x seeds, then tables + features
    python train_cbm.py --tables   # only rebuild tables from finished runs

Joint:       loss = class-weighted CE(diagnosis) + lam * sum_k CE(concept head k)
Independent: stage 1 = backbone + concept heads, concept loss only.
             stage 2 = diagnosis layer fitted on TRAIN ground-truth one-hot concepts, then applied
             to the stage-1 predicted concept probabilities.
Selection rules are in config.CBM. The test split is never read.

Writes checkpoints/cbm/<run>.pt, results/cbm/, features/cbm/<run>/{train,val}.npz.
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
from sklearn.metrics import balanced_accuracy_score

import config as C
from data import DermDataset, build_transform, class_counts, load_meta, make_loader
from models import ConceptBottleneck, load_cbm
from train_classifier import smoothed_pick
from utils import classification_metrics, fmt, set_seed

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
HEADS = list(C.CONCEPTS)
SIZES = [len(v) for v in C.CONCEPTS.values()]
CKPT = C.CKPT_DIR / "cbm"
OUT = C.RESULTS_DIR / "cbm"
FEAT = C.FEAT_DIR / "cbm"


# ---------------------------------------------------------------- data
def train_val():
    df = load_meta()
    return df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)


def concept_vocab(merge=None):
    """Value list per head; heads in `merge` (config.CONCEPT_MERGE) become [absent, present]."""
    merge = merge or {}
    out = {}
    for h, vals in C.CONCEPTS.items():
        if h in merge:
            assert set(merge[h]) == set(vals), f"{h}: merge rule must cover every value"
            out[h] = list(dict.fromkeys(merge[h][v] for v in vals))
        else:
            out[h] = list(vals)
    return out


def concept_index(df, merge=None):
    """n x 7 integer concept targets (index into CONCEPTS[head], or the merged vocabulary)."""
    merge = merge or {}
    vocab = concept_vocab(merge)
    out = np.zeros((len(df), len(HEADS)), dtype=np.int64)
    for j, h in enumerate(HEADS):
        vals = {v: i for i, v in enumerate(vocab[h])}
        raw = df[h].map(merge[h]) if h in merge else df[h]
        bad = set(raw) - set(vals)
        if bad:
            raise ValueError(f"{h}: values not in CONCEPTS: {bad}")
        out[:, j] = raw.map(vals).to_numpy()
    return out


def concept_lut(dfs, device, merge=None):
    """case_num -> concept targets, built from train/val rows only."""
    n = max(int(d.case_num.max()) for d in dfs) + 1
    lut = torch.full((n, len(HEADS)), -1, dtype=torch.long)
    for d in dfs:
        lut[torch.as_tensor(d.case_num.to_numpy())] = torch.as_tensor(concept_index(d, merge))
    return lut.to(device)


def onehot(idx):
    return np.concatenate([np.eye(k)[idx[:, j]] for j, k in enumerate(SIZES)], 1)


# ---------------------------------------------------------------- eval
@torch.no_grad()
def predict(model, loader, device, amp, lut):
    model.eval()
    dy, dp, cy, cp, pr = [], [], [], [], []
    for x, y, cn in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits, d = model(x.to(device, non_blocking=True))
        dy.append(y); dp.append(d.argmax(1).cpu())
        cy.append(lut[cn.to(device)].cpu())
        cp.append(torch.stack([l.argmax(1) for l in logits], 1).cpu())
        pr.append(model.probs(logits).cpu())
    cat = lambda t: torch.cat(t).numpy()
    return cat(dy), cat(dp), cat(cy), cat(cp), cat(pr)


def metrics(dy, dp, cy, cp):
    m = classification_metrics(dy, dp)
    cb = {f"c_{h}": balanced_accuracy_score(cy[:, j], cp[:, j]) for j, h in enumerate(HEADS)}
    mean_c = float(np.mean(list(cb.values())))
    return {"dx_bal_acc": m["bal_acc"], "dx_acc": m["acc"], **{f"recall_{c}": m[f"recall_{c}"] for c in C.CLASSES},
            **cb, "concept_bal_acc_mean": mean_c, "score": 0.5 * (m["bal_acc"] + mean_c)}


# ---------------------------------------------------------------- independent stage 2
def fit_dx_on_concepts(tr):
    """Diagnosis layer on TRAIN ground-truth one-hot concepts. Returns (W, b, train bal_acc)."""
    X, y = onehot(concept_index(tr)), tr["label"].to_numpy()
    lr = LogisticRegression(C=C.CBM["indep_C"], class_weight="balanced", max_iter=C.CBM["indep_max_iter"])
    lr.fit(X, y)
    return lr.coef_, lr.intercept_, lr


# ---------------------------------------------------------------- training
def run_name(mode, lam, seed):
    return f"joint_lam{lam:g}_seed{seed}" if mode == "joint" else f"independent_seed{seed}"


def train_one(mode, lam, seed, variant=None):
    """variant = key of config.CBM_IMPROVE["variants"] (None = the original Study 2 run)."""
    cfg = C.CBM["train"]
    spec = C.CBM_IMPROVE["variants"][variant] if variant else {}
    merge = C.CONCEPT_MERGE if spec.get("merge") else None
    vocab = concept_vocab(merge)
    sizes = [len(vocab[h]) for h in HEADS]
    size, geometry = spec.get("img_size", C.IMG_SIZE), spec.get("geometry", "squash")
    name = run_name(mode, lam, seed)
    if variant:
        out_dir, ckpt_path = OUT / "improve" / variant / "runs" / name, CKPT / "improve" / variant / f"{name}.pt"
    else:
        out_dir, ckpt_path = OUT / "runs" / name, CKPT / f"{name}.pt"
    if (out_dir / "result.json").exists() and ckpt_path.exists():
        print(f"{name}: done already, skipping")
        return json.loads((out_dir / "result.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg["amp"] and device == "cuda"
    tr, va = train_val()
    lut = concept_lut([tr, va], device, merge)
    counts = class_counts(tr["label"])
    dx_w = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)

    train_loader = make_loader(DermDataset(tr, build_transform(train=True, aug=cfg["aug"], size=size, geometry=geometry)),
                               cfg["batch_size"], cfg["num_workers"], shuffle=True, seed=seed)
    val_loader = make_loader(DermDataset(va, build_transform(train=False, size=size, geometry=geometry)),
                             cfg["batch_size"], cfg["num_workers"], seed=seed)

    model = ConceptBottleneck(sizes, len(C.CLASSES), pretrained=cfg["pretrained"]).to(device)
    extra = {}
    if mode == "independent":
        W, b, lr = fit_dx_on_concepts(tr)
        with torch.no_grad():
            model.dx.weight.copy_(torch.tensor(W)); model.dx.bias.copy_(torch.tensor(b))
        model.dx.requires_grad_(False)
        oracle = classification_metrics(va["label"].to_numpy(), lr.predict(onehot(concept_index(va))))
        extra = {"stage2_train_bal_acc_gt": balanced_accuracy_score(tr["label"], lr.predict(onehot(concept_index(tr)))),
                 "oracle_val_dx_bal_acc_gt_concepts": oracle["bal_acc"]}
    dx_ids = {id(p) for p in model.dx.parameters()}
    groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in dx_ids], "lr": cfg["lr"]}]
    if mode == "joint":
        groups.append({"params": list(model.dx.parameters()), "lr": C.CBM["dx_lr"]})
        extra = {"dx_lr": C.CBM["dx_lr"]}
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps = len(train_loader)
    total, warm = cfg["epochs"] * steps, cfg["warmup_epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ce_dx = nn.CrossEntropyLoss(weight=dx_w)
    if spec.get("concept_weighted"):
        cidx = concept_index(tr, merge)
        ces = []
        for j, k in enumerate(sizes):
            cnt = np.bincount(cidx[:, j], minlength=k).astype(np.float64)
            assert (cnt > 0).all(), f"{HEADS[j]}: value with no train cases"
            w = np.minimum(cnt.sum() / (k * cnt), spec.get("concept_weight_cap", np.inf))
            ces.append(nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device)))
        extra["concept_weights"] = {HEADS[j]: ces[j].weight.tolist() for j in range(len(HEADS))}
    else:
        ces = [nn.CrossEntropyLoss()] * len(HEADS)
    extra.update({"variant": variant, "img_size": size, "geometry": geometry, "merged": bool(merge)})

    log, states = [], []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, s_dx, s_c, n = time.time(), 0.0, 0.0, 0
        for x, y, cn in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            ct = lut[cn.to(device)]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits, d = model(x)
                lc = sum(ces[j](l.float(), ct[:, j]) for j, l in enumerate(logits))
                ld = ce_dx(d.float(), y)
                loss = ld + lam * lc if mode == "joint" else lc
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            s_dx += ld.item() * len(y); s_c += lc.item() * len(y); n += len(y)
        m = metrics(*predict(model, val_loader, device, amp, lut)[:4])
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        log.append({"epoch": epoch, "train_dx_loss": s_dx / n, "train_concept_loss": s_c / n, **m,
                    "sec": time.time() - t0})
        print(f"{name} ep {epoch:2d} | dx {s_dx / n:.3f} c {s_c / n:.3f} | val dx bal {m['dx_bal_acc']:.3f} "
              f"concept bal {m['concept_bal_acc_mean']:.3f} score {m['score']:.3f} | {time.time() - t0:.0f}s")

    sel = "score" if mode == "joint" else "concept_bal_acc_mean"
    i, sm_score, sm = smoothed_pick([r[sel] for r in log], cfg["smooth_window"])
    for r, v in zip(log, sm):
        r[f"{sel}_smoothed"], r["picked"] = v, r["epoch"] == i + 1
    pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)
    torch.save({"state_dict": states[i], "classes": C.CLASSES, "concepts": vocab, "concept_sizes": sizes,
                "variant": variant, "img_size": size, "geometry": geometry, "merge": merge,
                "mode": mode, "lam": lam, "seed": seed, "epoch": i + 1, "select_metric": sel,
                "select_smoothed": sm_score, "config": cfg}, ckpt_path)
    res = {"run": name, "mode": mode, "lam": lam if mode == "joint" else None, "seed": seed, "epoch": i + 1,
           "select_metric": sel, "select_smoothed": sm_score,
           **{k: v for k, v in log[i].items() if k not in ("epoch", "sec", "picked") and not k.endswith("_smoothed")},
           **extra}
    (out_dir / "result.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"{name}: picked epoch {i + 1} ({sel} smoothed {sm_score:.3f}) | val dx bal {res['dx_bal_acc']:.3f} "
          f"concept bal {res['concept_bal_acc_mean']:.3f}")
    return res


# ---------------------------------------------------------------- features
@torch.no_grad()
def extract_features(name):
    """Same as extract_features.extract_splits (eval transform, fp32, no autocast), train/val only."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = CKPT / f"{name}.pt"
    model = load_cbm(ckpt_path, device)
    seed = torch.load(ckpt_path, map_location="cpu", weights_only=False)["seed"]
    d = FEAT / name
    d.mkdir(parents=True, exist_ok=True)
    for split, part in zip(["train", "val"], train_val()):
        loader = make_loader(DermDataset(part, build_transform(train=False)), C.FEAT["batch_size"], C.FEAT["num_workers"])
        feats, probs, ids = [], [], []
        for x, _, cn in loader:
            f = model.features(x.to(device)).float()
            feats.append(f.cpu()); probs.append(model.probs(model.concept_logits(f)).cpu()); ids.append(cn)
        feats, probs, ids = torch.cat(feats).numpy(), torch.cat(probs).numpy(), torch.cat(ids).numpy()
        assert (ids == part["case_num"].to_numpy()).all()
        np.savez(d / f"{split}.npz", feats=feats, concept_probs=probs, case_num=ids, label=part["label"].to_numpy(),
                 diagnosis=part["diagnosis"].to_numpy(), **{c: part[c].to_numpy() for c in C.CHECKLIST},
                 classifier=f"cbm/{name}.pt", classifier_seed=seed)
    print(f"features: {d} (train/val, 512-d + 27 concept probs)")


# ---------------------------------------------------------------- tables
def ms(df, cols):
    return pd.DataFrame({"metric": cols, "mean": [df[c].mean() for c in cols], "std": [df[c].std() for c in cols]})


def tables():
    runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*/result.json"))])
    runs.to_csv(OUT / "runs.csv", index=False)
    runs["variant"] = np.where(runs["mode"] == "joint", "joint lam=" + runs["lam"].map(lambda v: f"{v:g}"), "independent")
    rec = [f"recall_{c}" for c in C.CLASSES]
    heads = [f"c_{h}" for h in HEADS]
    key = ["dx_bal_acc"] + rec + ["concept_bal_acc_mean"] + heads + ["score"]

    g = runs.groupby("variant", sort=False)
    summ = pd.concat({v: ms(d, key).set_index("metric") for v, d in g}, axis=1)
    summ.columns = [f"{v} {s}" for v, s in summ.columns]
    summ.to_csv(OUT / "summary_mean_std.csv")

    joint = runs[runs["mode"] == "joint"].groupby("lam")["score"].agg(["mean", "std", "count"]).reset_index()
    full = joint[joint["count"] == len(C.CBM["seeds"])]
    chosen = None
    if len(full) == len(C.CBM["lambda_sweep"]):
        lam = float(full.loc[full["mean"].idxmax(), "lam"])
        sub = runs[(runs["mode"] == "joint") & (runs["lam"] == lam)].sort_values("score")
        med = sub.iloc[len(sub) // 2]
        chosen = {"lam": lam, "rule": "max mean val score over seeds; score = 0.5*(dx bal_acc + mean concept bal_acc)",
                  "median_seed": int(med.seed), "median_seed_ckpt": f"checkpoints/cbm/{med.run}.pt",
                  "sweep": joint.to_dict("records")}
        (OUT / "chosen.json").write_text(json.dumps(chosen, indent=2))

    # Study 1 classifier, same seeds, same val.
    s1 = pd.read_csv(C.RESULTS_DIR / "classifier" / "final_seeds.csv").rename(columns={"val_bal_acc": "dx_bal_acc"})
    order = ([f"joint lam={chosen['lam']:g}"] if chosen else []) + \
            [v for v in runs.variant.unique() if not chosen or v != f"joint lam={chosen['lam']:g}"]
    cmp_rows = []
    for metric in ["dx_bal_acc"] + rec:
        row = {"metric": metric, "Study 1 classifier": f"{s1[metric].mean():.3f} ± {s1[metric].std():.3f}"}
        for v in order:
            d = runs[runs.variant == v]
            row[v] = f"{d[metric].mean():.3f} ± {d[metric].std():.3f}"
        cmp_rows.append(row)
    for metric in ["concept_bal_acc_mean"] + heads + ["score"]:
        row = {"metric": metric, "Study 1 classifier": "-"}
        for v in order:
            d = runs[runs.variant == v]
            row[v] = f"{d[metric].mean():.3f} ± {d[metric].std():.3f}"
        cmp_rows.append(row)
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(OUT / "comparison_val.csv", index=False)

    print("\n##### lambda sweep (joint), val score = 0.5*(dx bal_acc + mean concept bal_acc), mean over seeds")
    print(fmt(joint))
    if chosen:
        print(f"chosen lambda = {chosen['lam']:g}; median seed {chosen['median_seed']} ({chosen['median_seed_ckpt']})")
    print("\n##### VAL, mean ± std over seeds %s (test not read)" % C.CBM["seeds"])
    print(cmp.to_string(index=False))
    ind = runs[runs["mode"] == "independent"]
    if len(ind):
        print(f"\nindependent stage 2 on GROUND-TRUTH concepts: train bal_acc {ind.stage2_train_bal_acc_gt.mean():.3f}, "
              f"val bal_acc {ind.oracle_val_dx_bal_acc_gt_concepts.mean():.3f} (oracle, info only)")
    print("\nper run:")
    print(fmt(runs[["run", "epoch", "dx_bal_acc", "concept_bal_acc_mean", "score"]]))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.tables:
        for seed in C.CBM["seeds"]:
            for lam in C.CBM["lambda_sweep"]:
                train_one("joint", lam, seed)
            train_one("independent", None, seed)
    chosen = tables()
    if not a.tables and chosen:
        for seed in C.CBM["seeds"]:
            for name in (run_name("joint", chosen["lam"], seed), run_name("independent", None, seed)):
                extract_features(name)


if __name__ == "__main__":
    main()
