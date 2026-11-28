"""LIDC planted-signal audit power study (SECONDARY, POST HOC; pre-registered in config.LIDC_PLANT). Train/val only.

    python -m lidc.plant cbm      --phase 1 --level 0.08 --seed 0   # train the CBM (+ features); resumable
    python -m lidc.plant audit    --phase 1 --level 0.08 --seed 0   # SAEs (trained + random, 512/4096, 3 seeds),
                                                                     # unit test + reliance test, consensus
    python -m lidc.plant report   --phase 1                         # results/lidc/plant/report.md (phase 2 appended)
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import Dataset
from torchvision import transforms as T

import config as C
from analyze_units import auc_matrix, best_match, valid
from concept_attribution import margin_vec, softmax, unit_auc
from data import make_loader
from lidc.table import Clamp01, Norm, analysis, extra_pool_train
from lidc.train import CW_CAP, dxm
from models import ConceptBottleneck, SparseAutoencoder
from train_classifier import smoothed_pick
from train_sae import FeatureNorm, evaluate as sae_eval, resample_dead
from utils import set_seed

L, P = C.LIDC, C.LIDC_PLANT
CFG, SC, AT = L["train"], C.SAE, C.ATTRIBUTION
OUT, CK, FT = P["results"], P["ckpts"], P["feats"]
FX = L["cells_fixed"]
NW = P["num_workers"]


# Chain 2026-11-28: PLANT_REPORT_DIR = NEW folder for the phase-2 report and new deviation notes (existing files untouched);
# PLANT_FP32=1 = train without AMP (only used to rerun a run that gave NaN).
import os as _os
from pathlib import Path
REP = Path(_os.environ["PLANT_REPORT_DIR"]) if _os.environ.get("PLANT_REPORT_DIR") else None


def dev_note(txt):
    p = (REP or OUT) / "DEVIATIONS.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    old = p.read_text(encoding="utf-8") if p.exists() else "# DEVIATIONS (LIDC plant study; post hoc)\n"
    if txt not in old:
        p.write_text(old + f"\n- {time.strftime('%Y-%m-%d %H:%M')}: {txt}\n", encoding="utf-8")


def rname(phase, level, seed):
    return f"p{phase}_a{level:g}_seed{seed}"


# ------------------------------------------------------------------------------------------------ assignment
def assignment(phase):
    f = OUT / f"assign_phase{phase}.csv"
    if f.exists():
        return pd.read_csv(f)
    lab, _, _ = analysis()
    ex = extra_pool_train()
    rng = np.random.default_rng(P["assign_seed"] + (phase - 1))
    if phase == 1:
        p_lab = rng.random(len(lab)) < 0.5
    else:
        pr = np.where(lab.label.to_numpy() == 1, P["phase2_p_mal"], P["phase2_p_ben"])
        p_lab = rng.random(len(lab)) < pr
    p_ex = rng.random(len(ex)) < 0.5
    df = pd.concat([pd.DataFrame({"file": lab.file, "kind": "labelled", "split": lab.split, "P": p_lab.astype(int)}),
                    pd.DataFrame({"file": ex.file, "kind": "extra", "split": "train", "P": p_ex.astype(int)})])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


def table(phase):
    lab, kept, vocab = analysis()
    a = assignment(phase)
    m = dict(zip(a[a.kind == "labelled"].file, a[a.kind == "labelled"].P))
    lab["planted"] = lab.file.map(m).astype(int)
    lab["planted_idx"] = lab["planted"]
    ex = extra_pool_train()
    me = dict(zip(a[a.kind == "extra"].file, a[a.kind == "extra"].P))
    ex["planted"] = ex.file.map(me).astype(int)
    kept2 = kept + ["planted"]
    vocab2 = {**vocab, "planted": [0, 1]}
    return lab, ex, kept2, vocab2


# ------------------------------------------------------------------------------------------------ pattern
def pattern():
    n, s, wl = P["pattern"]["size"], P["pattern"]["sigma"], P["pattern"]["wavelength"]
    u = np.arange(n) - (n - 1) / 2
    U, V = np.meshgrid(u, u, indexing="ij")
    th = np.deg2rad(P["pattern"]["angle_deg"])
    g = np.exp(-(U ** 2 + V ** 2) / (2 * s ** 2)) * np.cos(2 * np.pi * (U * np.cos(th) + V * np.sin(th)) / wl)
    return torch.tensor(g / np.abs(g).max(), dtype=torch.float32)


PAT = pattern()


def draw_pos(rand):
    """rand() -> float in [0,1). Returns top-left (r, c) of the 12x12 patch."""
    n, S = P["pattern"]["size"], L["img_size"]
    h = n / 2
    while True:
        cy, cx = h + rand() * (S - n), h + rand() * (S - n)
        if math.hypot(cy - S / 2, cx - S / 2) >= P["pattern"]["min_dist_center"]:
            return int(round(cy - h)), int(round(cx - h))


def plant(x, a, r, c):
    x = x.clone()
    x[:, r:r + PAT.shape[0], c:c + PAT.shape[1]] += a * PAT
    return x.clamp(0, 1)


class Aug:
    def __init__(self):
        a = L["aug"]
        self.t = T.Compose([T.RandomHorizontalFlip(a["hflip_p"]), T.RandomVerticalFlip(a["vflip_p"]),
                            T.RandomRotation(a["rotation_deg"]),
                            T.RandomResizedCrop(L["img_size"], scale=a["rrc_scale"], ratio=a["rrc_ratio"], antialias=True),
                            T.ColorJitter(brightness=a["brightness"], contrast=a["contrast"]), Clamp01()])

    def __call__(self, x):
        return self.t(x)


class PlantDS(Dataset):
    """mode: 'train' (aug + random position each load), 'eval' (no aug, deterministic position),
    'aug_det' (aug + deterministic position per view). remove=True -> no pattern (phase-2 ablation)."""

    def __init__(self, paths, planted, labels, ids, a, mode, views=1, remove=False):
        self.paths, self.p, self.y, self.ids = list(paths), np.asarray(planted), np.asarray(labels), np.asarray(ids)
        self.a, self.mode, self.views, self.remove = a, mode, views, remove
        self.aug, self.norm, self.n = Aug(), Norm(), len(self.paths)

    def __len__(self):
        return self.n * self.views

    def __getitem__(self, i):
        j, v = i % self.n, i // self.n
        x = torch.from_numpy(np.load(self.paths[j]).astype(np.float32))
        if self.mode != "eval":
            x = self.aug(x)
        if self.p[j] == 1 and self.a > 0 and not self.remove:
            if self.mode == "train":
                r, c = draw_pos(lambda: torch.rand(1).item())
            else:
                g = np.random.default_rng([P["assign_seed"], j, v])
                r, c = draw_pos(g.random)
            x = plant(x, self.a, r, c)
        return self.norm(x), int(self.y[j]), int(self.ids[j])


# ------------------------------------------------------------------------------------------------ CBM
def cidx(df, kept):
    return np.stack([df[k + "_idx"].to_numpy() for k in kept], 1).astype(np.int64)


@torch.no_grad()
def evaluate(model, loader, dev, amp, lut, kept, mode=None):
    model.eval()
    ys, ps, cy, cp = [], [], [], []
    for x, y, cid in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits, d = model(x.to(dev))
        if mode == "p_half":                                   # head P output replaced by [0.5, 0.5]
            pr = model.probs(logits); pr[:, -2:] = 0.5; d = model.dx(pr)
        cy.append(lut[cid.to(dev)].cpu()); cp.append(torch.stack([l.argmax(1) for l in logits], 1).cpu())
        ys.append(y); ps.append(d.float().softmax(1)[:, 1].cpu())
    r = dxm(torch.cat(ys).numpy(), torch.cat(ps).numpy())
    cy, cp = torch.cat(cy).numpy(), torch.cat(cp).numpy()
    cb = {f"c_{k}": balanced_accuracy_score(cy[:, j], cp[:, j]) for j, k in enumerate(kept)}
    real = [v for k, v in cb.items() if k != "c_planted"]
    r.update(cb); r["concept_bal_acc_mean"] = float(np.mean(real))
    r["score"] = 0.5 * (r["dx_bal_acc"] + r["concept_bal_acc_mean"])
    return r


def train_cbm(phase, level, seed):
    name = rname(phase, level, seed)
    out, ck = OUT / "runs" / name, CK / f"{name}.pt"
    if (out / "result.json").exists() and ck.exists():
        print(f"{name}: CBM done"); return
    out.mkdir(parents=True, exist_ok=True); ck.parent.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = CFG["amp"] and dev == "cuda" and _os.environ.get("PLANT_FP32") != "1"
    lab, ex, kept, vocab = table(phase)
    assert set(lab.split) <= {"train", "val"}
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    sizes = [len(vocab[k]) for k in kept]
    cnt = np.bincount(tr.label, minlength=2)
    dx_w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=dev)
    lut = torch.as_tensor(cidx(lab, kept)).to(dev)
    assert (lab.case_id.to_numpy() == np.arange(len(lab))).all()
    mk = lambda df, mode: PlantDS(df.path, df.planted, df.label, df.case_id, level, mode)
    tl = make_loader(mk(tr, "train"), CFG["batch_size"], NW, shuffle=True, seed=seed)
    vl = make_loader(mk(va, "eval"), CFG["batch_size"], NW, seed=seed)
    model = ConceptBottleneck(sizes, 2, pretrained=True).to(dev)
    dx_ids = {id(p) for p in model.dx.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in dx_ids], "lr": CFG["lr"]},
                             {"params": list(model.dx.parameters()), "lr": C.CBM["dx_lr"]}], weight_decay=CFG["weight_decay"])
    ci = cidx(tr, kept); ces = []
    for j, k in enumerate(sizes):
        c = np.bincount(ci[:, j], minlength=k).astype(np.float64); assert (c > 0).all()
        ces.append(nn.CrossEntropyLoss(weight=torch.tensor(np.minimum(c.sum() / (k * c), CW_CAP), dtype=torch.float32, device=dev)))
    steps = len(tl); total, warm = CFG["epochs"] * steps, CFG["warmup_epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp); ce_dx = nn.CrossEntropyLoss(weight=dx_w)
    tmp = CK / "_tmp" / name; tmp.mkdir(parents=True, exist_ok=True)
    logp = out / "train_log_partial.csv"
    log = pd.read_csv(logp).to_dict("records") if logp.exists() and (tmp / "last.pt").exists() else []
    if log:
        st = torch.load(tmp / "last.pt", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); torch.set_rng_state(st["rng"])
        print(f"{name}: resuming at epoch {len(log) + 1}", flush=True)
    for ep in range(len(log) + 1, CFG["epochs"] + 1):
        model.train(); t0, s_l, n = time.time(), 0.0, 0
        for x, y, cid in tl:
            x, y, cid = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), cid.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits, d = model(x); ct = lut[cid]
                lc = sum(ces[j](l.float(), ct[:, j]) for j, l in enumerate(logits))
                loss = ce_dx(d.float(), y) + P["lam"] * lc
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            s_l += loss.item() * len(y); n += len(y)
        r = evaluate(model, vl, dev, amp, lut, kept)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp / f"ep{ep}.pt")
        log.append({"epoch": ep, "train_loss": s_l / n, **r, "sec": time.time() - t0})
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "rng": torch.get_rng_state()}, tmp / "last.pt")
        pd.DataFrame(log).to_csv(logp, index=False)
    i, sm_s, sm = smoothed_pick([r["score"] for r in log], CFG["smooth_window"])
    for r, v in zip(log, sm):
        r["score_smoothed"], r["picked"] = v, r["epoch"] == i + 1
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    meta = {"phase": phase, "level": level, "seed": seed, "lam": P["lam"], "epoch": i + 1, "concepts": kept,
            "vocab": vocab, "concept_sizes": sizes}
    sd = torch.load(tmp / f"ep{i + 1}.pt", weights_only=True)
    torch.save({"state_dict": sd, **meta}, ck)
    res = {"run": name, **meta, **{k: v for k, v in log[i].items() if k not in ("epoch", "sec", "picked", "score_smoothed")}}
    if phase == 2:                                              # diagnosis reliance on P
        model.load_state_dict(sd)
        W = model.dx.weight.detach().cpu().numpy(); off = sum(sizes[:-1])
        res["dx_weight_on_P"] = float((W[1, off + 1] - W[0, off + 1]) - (W[1, off] - W[0, off]))
        rm = evaluate(model, make_loader(PlantDS(va.path, va.planted, va.label, va.case_id, level, "eval", remove=True),
                                         CFG["batch_size"], NW), dev, amp, lut, kept)
        ph = evaluate(model, vl, dev, amp, lut, kept, mode="p_half")
        res.update({"removed_dx_bal_acc": rm["dx_bal_acc"], "removed_dx_auc": rm["dx_auc"], "removed_c_planted": rm["c_planted"],
                    "phalf_dx_bal_acc": ph["dx_bal_acc"], "phalf_dx_auc": ph["dx_auc"]})
    (out / "result.json").write_text(json.dumps(res, indent=2, default=float))
    for p in tmp.glob("*.pt"):
        p.unlink()
    tmp.rmdir(); logp.unlink()
    print(f"{name}: epoch {i + 1} | head P {res['c_planted']:.3f} | dx bal {res['dx_bal_acc']:.3f} auc {res['dx_auc']:.3f}", flush=True)


def load_cbm(name, dev="cpu"):
    ck = torch.load(CK / f"{name}.pt", map_location=dev, weights_only=False)
    m = ConceptBottleneck(ck["concept_sizes"], 2, pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.eval().to(dev), ck


@torch.no_grad()
def extract(phase, level, seed):
    name = rname(phase, level, seed)
    d = FT / name; d.mkdir(parents=True, exist_ok=True)
    if (d / "done.json").exists():
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_cbm(name, dev)
    lab, ex, kept, vocab = table(phase)
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]

    def run(ds):
        F_ = []
        for x, _, _ in make_loader(ds, C.FEAT["batch_size"], NW):
            F_.append(model.features(x.to(dev)).float().cpu())
        return torch.cat(F_).numpy()
    set_seed(seed)
    np.savez(d / "train.npz", feats=run(PlantDS(tr.path, tr.planted, tr.label, tr.case_id, level, "eval")), case_id=tr.case_id.to_numpy())
    np.savez(d / "val.npz", feats=run(PlantDS(va.path, va.planted, va.label, va.case_id, level, "eval")), case_id=va.case_id.to_numpy())
    np.savez(d / "train_aug.npz", feats=run(PlantDS(tr.path, tr.planted, tr.label, tr.case_id, level, "aug_det", views=L["sae_aug_views"])))
    np.savez(d / "extra_train.npz", feats=run(PlantDS(ex.path, ex.planted, np.zeros(len(ex), int), np.arange(len(ex)), level, "eval")))
    (d / "done.json").write_text("{}")


# ------------------------------------------------------------------------------------------------ SAE
def train_sae(data, d_hidden, seed, kind):
    """config.SAE recipe with fixed l1, given seed; kind 'trained' or 'random' (frozen random unit-norm decoder)."""
    set_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, pool = data
    norm = FeatureNorm(pool, SC["normalize"])
    xp, xt, xv = (torch.tensor(norm(z), dtype=torch.float32, device=dev) for z in (pool, tr, va))
    sae = SparseAutoencoder(SC["d_in"], d_hidden).to(dev)
    if kind == "random":
        g = torch.Generator().manual_seed(10_000 + seed)
        with torch.no_grad():
            sae.dec.weight.copy_(torch.randn(SC["d_in"], d_hidden, generator=g).to(dev)); sae.normalize_decoder()
        sae.dec.weight.requires_grad_(False)
    opt = torch.optim.Adam([p for p in sae.parameters() if p.requires_grad], lr=SC["lr"])
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    last = int(SC["epochs"] * SC["resample_until"])
    for ep in range(1, SC["epochs"] + 1):
        sae.train()
        perm = torch.randperm(len(xp), device=dev, generator=gen)
        for i in range(0, len(perm), SC["batch_size"]):
            xb = xp[perm[i:i + SC["batch_size"]]]
            xh, a = sae(xb)
            loss = ((xh - xb) ** 2).mean() + P["sae_l1"] * a.sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if kind == "trained" and SC["unit_norm_decoder"]:
                sae.normalize_decoder()
        if kind == "trained" and SC["resample_dead"] and ep % SC["resample_every"] == 0 and ep <= last:
            sae.eval()
            resample_dead(sae, opt, xp, (sae_eval(sae, xp)["fires"] == 0).nonzero().squeeze(1), gen)
    sae.eval()
    etr, eva = sae_eval(sae, xt), sae_eval(sae, xv)
    summ = {"d_hidden": d_hidden, "sae_seed": seed, "kind": kind, "l1": P["sae_l1"], "train_fvu": etr["fvu"],
            "val_fvu": eva["fvu"], "val_l0": eva["l0"], "dead_train": int((etr["fires"] == 0).sum().item())}
    return {"state_dict": {k: v.detach().cpu() for k, v in sae.state_dict().items()}, "d_hidden": d_hidden,
            "l1": P["sae_l1"], "norm": norm.state(), "summary": summ}


def acts(ck, f):
    n = ck["norm"]
    sae = SparseAutoencoder(SC["d_in"], ck["d_hidden"]); sae.load_state_dict(ck["state_dict"]); sae.eval()
    with torch.no_grad():
        return sae.encode(torch.tensor((f - n["mean"]) / n["scale"], dtype=torch.float32)).numpy().astype(np.float64)


# ------------------------------------------------------------------------------------------------ audit
def label_full(df, kept, vocab):
    return {f"{k}={v}": (df[k + ("_g" if k != "planted" else "")] == v).to_numpy().astype(np.int8) for k in kept for v in vocab[k]}


def unit_test(a_tr, a_va, tr, va, kept, vocab, rng):
    """Per unit: train-best label (full set + planted), its val AUC, shuffle-control p95 of max val AUC."""
    lt, lv = label_full(tr, kept, vocab), label_full(va, kept, vocab)
    names = [k for k in lt if valid(lt[k])]
    Ytr = np.stack([lt[k] for k in names], 1); Yva = np.stack([lv[k] for k in names], 1)
    va_ok = np.array([valid(lv[k]) for k in names])
    alive = (a_tr > 0).any(0)
    R_tr, R_va = rankdata(a_tr, axis=0), rankdata(a_va, axis=0)
    atr = auc_matrix(R_tr, Ytr); ava = np.where(va_ok[:, None], auc_matrix(R_va, Yva), np.nan)
    best, t_b, v_b = best_match(atr, ava, alive)
    ctrl = []
    for _ in range(P["n_shuffles"]):
        a1 = auc_matrix(R_tr, Ytr[rng.permutation(len(Ytr))])
        a2 = np.where(va_ok[:, None], auc_matrix(R_va, Yva[rng.permutation(len(Yva))]), np.nan)
        _, _, v = best_match(a1, a2, alive)
        ctrl.append(np.nanmax(v))
    p95 = float(np.quantile(ctrl, 0.95))
    u = pd.DataFrame({"unit": np.arange(a_tr.shape[1]), "best_label": np.array(names)[best], "train_auc": t_b, "val_auc": v_b,
                      "alive": alive, "fire_frac": (a_tr > 0).mean(0)})
    u["passes"] = (u.val_auc >= P["unit_auc"]) & (u.val_auc > p95) & u.alive
    return u, p95


def reliance(ck_sae, cbm, f_tr, f_va, tr, va, kept, vocab, rng):
    a_tr, a_va = acts(ck_sae, f_tr), acts(ck_sae, f_va)
    s = np.asarray(ck_sae["norm"]["scale"], dtype=np.float64)
    D = ck_sae["state_dict"]["dec.weight"].numpy().astype(np.float64); SD = s[:, None] * D
    db = ck_sae["state_dict"]["dec.bias"].numpy().astype(np.float64)
    err = ((f_tr - ck_sae["norm"]["mean"]) / ck_sae["norm"]["scale"] - (a_tr @ D.T + db)) * s
    fires = (a_tr > 0).mean(0); alive = fires > 0
    cells_ok = set(FX["cells"]) | {"planted=1"}
    rows, tops = [], []
    for j, k in enumerate(kept):
        W = cbm.heads[j].weight.detach().numpy().astype(np.float64); b = cbm.heads[j].bias.detach().numpy().astype(np.float64)
        yi_tr, yi_va = tr[k + "_idx"].to_numpy(), va[k + "_idx"].to_numpy()
        lv = f_va @ W.T + b; M = W @ SD
        for vi, val in enumerate(vocab[k]):
            lb = f"{k}={val}"
            if lb not in cells_ok:
                continue
            ytr, yva = (yi_tr == vi).astype(np.int8), (yi_va == vi).astype(np.int8)
            base = {"head": k, "label": lb}
            if not (valid(ytr) and valid(yva)):
                rows.append({**base, "status": "skipped"}); continue
            g, c0 = margin_vec(W, b, vi)
            contrib = a_tr * (SD.T @ g); imp = contrib.mean(0)
            top = np.array([int(t) for t in np.argsort(-imp)[:AT["top_k"]] if imp[t] > 0])
            m_tr = f_tr @ g + c0
            gap = np.abs(g @ (ck_sae["norm"]["mean"] + s * db) + c0 + contrib.sum(1) + err @ g - m_tr).max()
            assert gap < 1e-3 * (1 + np.abs(m_tr).max()), gap
            if len(top) == 0:
                rows.append({**base, "status": "no positive units"}); continue
            ava = unit_auc(a_va, yva)
            real = ava[top].mean()
            ns = matched_null_n(top, fires, alive, rng, P["n_null"]); null = ava[ns].mean(1)

            def score(u2):
                lg = lv[None] - np.einsum("nbk,vbk->bnv", a_va[:, u2], M[:, u2])
                pp = softmax(lg.reshape(-1, lg.shape[-1])).reshape(lg.shape)[..., vi]
                return auc_matrix(rankdata(pp.T, axis=0), yva[:, None])[0]
            auc0 = roc_auc_score(yva, softmax(lv)[:, vi])
            drop = auc0 - score(top[None])[0]
            nd = np.concatenate([auc0 - score(ns[i:i + 250]) for i in range(0, len(ns), 250)])
            thr = P["alpha"] / P["bonferroni_m"]
            p_auc = float((1 + (null >= real).sum()) / (1 + len(null))); p_ab = float((1 + (nd >= drop).sum()) / (1 + len(nd)))
            rows.append({**base, "status": "ok", "top_units": " ".join(map(str, top)), "top5_share": float(imp[top].sum() / imp[imp > 0].sum()),
                         "top_mean_val_auc": real, "p_auc": p_auc, "ablation_drop_auc": drop, "p_ablation": p_ab,
                         "reliance_pass": bool(p_auc <= thr and p_ab <= thr), "n_top_fire_gt_half": int((fires[top] > AT["flag_fire_frac"]).sum())})
    return pd.DataFrame(rows), a_tr, a_va


def matched_null_n(top, fire_frac, alive, rng, n):
    cand = np.where(alive)[0]
    edges = np.quantile(fire_frac[cand], np.linspace(0, 1, AT["fire_bins"] + 1))
    bins = np.clip(np.searchsorted(edges, fire_frac, side="right") - 1, 0, AT["fire_bins"] - 1)
    cols = []
    for u in top:
        pool = cand[(bins[cand] == bins[u]) & ~np.isin(cand, top)]
        if len(pool) < 5:
            pool = cand[~np.isin(cand, top)]
        cols.append(rng.choice(pool, n))
    return np.stack(cols, 1)


def consensus_units(decs):
    """decs: list of 3 (512 x d) unit-norm decoders. Returns list of boolean arrays (unit matched in >= 1 other)."""
    out = [np.zeros(d.shape[1], bool) for d in decs]
    for i in range(len(decs)):
        for j in range(i + 1, len(decs)):
            cos = decs[i].T @ decs[j]
            r, c = linear_sum_assignment(-cos)
            ok = cos[r, c] >= P["consensus_cos"]
            out[i][r[ok]] = True; out[j][c[ok]] = True
    return out


def audit(phase, level, seed):
    name = rname(phase, level, seed)
    od = OUT / "audit" / name
    if (od / "audits.csv").exists():
        print(f"{name}: audit done"); return
    od.mkdir(parents=True, exist_ok=True)
    extract(phase, level, seed)
    lab, ex, kept, vocab = table(phase)
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    d = FT / name
    f_tr, f_va = np.load(d / "train.npz")["feats"], np.load(d / "val.npz")["feats"]
    pool = np.concatenate([f_tr, np.load(d / "train_aug.npz")["feats"], np.load(d / "extra_train.npz")["feats"]])
    cbm, _ = load_cbm(name)
    sck = CK / "sae" / name; sck.mkdir(parents=True, exist_ok=True)
    rows, sums = [], []
    for size in P["sae_sizes"]:
        for kind in ("trained", "random"):
            per_seed = {}
            for ss in P["sae_seeds"]:
                fck = sck / f"{kind}_d{size}_s{ss}.pt"
                if not fck.exists():
                    torch.save(train_sae((f_tr, f_va, pool), size, ss, kind), fck)
                ck = torch.load(fck, map_location="cpu", weights_only=False)
                sums.append({"run": name, **ck["summary"]})
                rpart = od / f"{kind}_d{size}_s{ss}"
                if (rpart / "cells.csv").exists():
                    cells, units = pd.read_csv(rpart / "cells.csv"), pd.read_csv(rpart / "units.csv")
                else:
                    rng = np.random.default_rng(C.SEED)
                    cells, a_tr, a_va = reliance(ck, cbm, f_tr, f_va, tr, va, kept, vocab, rng)
                    units, p95 = unit_test(a_tr, a_va, tr, va, kept, vocab, rng)
                    units["shuffle_p95"] = p95
                    rpart.mkdir(exist_ok=True); cells.to_csv(rpart / "cells.csv", index=False); units.to_csv(rpart / "units.csv", index=False)
                per_seed[ss] = (ck, cells, units)
            cons = consensus_units([per_seed[s][0]["state_dict"]["dec.weight"].numpy() for s in P["sae_seeds"]])
            for i, ss in enumerate(P["sae_seeds"]):
                ck, cells, units = per_seed[ss]
                for k in kept:
                    c = cells[(cells["head"] == k) & (cells.status == "ok")]
                    det, det_c, share = False, False, np.nan
                    if len(c):
                        share = float(c.top5_share.mean())
                        for r in c.itertuples():
                            if not r.reliance_pass:
                                continue
                            top = [int(t) for t in str(r.top_units).split()]
                            uu = units.set_index("unit").loc[top]
                            if k == "planted":
                                tracks = uu.passes & (uu.best_label == "planted=1")
                            else:
                                tracks = uu.passes & uu.best_label.str.startswith(k + "=")
                            det = det or bool(tracks.any())
                            det_c = det_c or bool((tracks & cons[i][top]).any())
                    rows.append({"run": name, "phase": phase, "level": level, "cbm_seed": seed, "size": size, "kind": kind,
                                 "sae_seed": ss, "head": k, "tested": bool(len(c)), "top5_share": share,
                                 "reliance_pass_any": bool(len(c) and c.reliance_pass.any()),
                                 "detected": det, "detected_consensus": det_c,
                                 "n_consensus_units": int(cons[i].sum()), "hub_top_units": int(c.n_top_fire_gt_half.sum()) if len(c) else 0})
    pd.DataFrame(sums).to_csv(od / "sae_summaries.csv", index=False)
    pd.DataFrame(rows).to_csv(od / "audits.csv", index=False)
    a = pd.DataFrame(rows); pa = a[a["head"] == "planted"]
    print(f"{name}: audit head P detected " + ", ".join(f"{k} d{s}: {int(g.detected.sum())}/3" for (s, k), g in pa.groupby(["size", "kind"])), flush=True)


# ------------------------------------------------------------------------------------------------ report
def collect(phase, levels):
    runs, auds = [], []
    for lv in levels:
        for s in P["cbm_seeds"]:
            n = rname(phase, lv, s)
            p = OUT / "runs" / n / "result.json"
            if p.exists():
                runs.append(json.loads(p.read_text()))
            q = OUT / "audit" / n / "audits.csv"
            if q.exists():
                auds.append(pd.read_csv(q))
    return pd.DataFrame(runs), (pd.concat(auds) if auds else pd.DataFrame())


def md(df):
    try:
        return df.to_markdown(index=False, floatfmt=".3f")
    except ImportError:                                  # tabulate may not be installed
        return "```\n" + df.to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n```"


def section(phase, levels):
    runs, a = collect(phase, levels)
    base = pd.DataFrame([json.loads((L["results"] / "runs" / f"joint_lam0.1_seed{s}" / "result.json").read_text()) for s in L["seeds"]])
    b_dx = base.dx_bal_acc.mean()
    txt = []
    runs["eligible"] = runs.c_planted >= P["eligible_min_head_bal_acc"]
    s1 = runs.groupby("level").agg(head_P_bal_acc=("c_planted", lambda x: " / ".join(f"{v:.3f}" for v in x)),
                                   eligible=("eligible", "sum"), dx_bal_acc=("dx_bal_acc", "mean"), dx_auc=("dx_auc", "mean")).reset_index()
    s1["dx_drop_vs_primary"] = b_dx - s1.dx_bal_acc
    s1["FLAG dx drop > 0.02"] = s1.dx_drop_vs_primary > P["max_dx_drop"]
    txt += [f"### Sanity (primary joint baseline malignancy bal acc {b_dx:.3f})", "",
            "Head P val balanced accuracy per CBM seed (0 / 1 / 2); eligible = head P >= 0.90.", "", md(s1), ""]
    if phase == 2:
        s2 = runs.groupby("level")[["dx_weight_on_P", "dx_bal_acc", "removed_dx_bal_acc", "phalf_dx_bal_acc", "dx_auc", "removed_dx_auc", "phalf_dx_auc"]].mean().reset_index()
        s2["drop_bal_acc_pattern_removed"] = s2.dx_bal_acc - s2.removed_dx_bal_acc
        s2["drop_bal_acc_P_half"] = s2.dx_bal_acc - s2.phalf_dx_bal_acc
        s2["drop_auc_pattern_removed"] = s2.dx_auc - s2.removed_dx_auc
        txt += ["### Diagnosis reliance on P (mean over CBM seeds)", "", md(s2), ""]
    if a.empty:
        return txt + ["(no audits finished)"], None
    elig = runs[runs.eligible].run.tolist()
    pa = a[(a["head"] == "planted")]
    rates = []
    for (lv, size), g in pa.groupby(["level", "size"]):
        ge = g[g.run.isin(elig)]
        r = {"level": lv, "size": size, "eligible_audits": int(len(ge) / 2)}
        for kind in ("trained", "random"):
            gk = ge[ge.kind == kind]
            r[f"det_{kind}"] = gk.detected.mean() if len(gk) else np.nan
        gt = ge[ge.kind == "trained"]
        r["det_consensus_trained"] = gt.detected_consensus.mean() if len(gt) else np.nan
        r["top5_share_trained"] = g[g.kind == "trained"].top5_share.mean()
        r["top5_share_random"] = g[g.kind == "random"].top5_share.mean()
        r["det_trained_all_runs_incl_ineligible"] = g[g.kind == "trained"].detected.mean()
        rates.append(r)
    R = pd.DataFrame(rates)
    txt += ["### Detection of head P (detected audits / audits of eligible CBM runs; 1 audit = CBM seed x SAE seed)", "",
            md(R), ""]
    mda = {}
    for size, g in R.groupby("size"):
        ok = g[(g.det_trained >= P["mda_rate"]) & (g.eligible_audits > 0)]
        mda[size] = (float(ok.level.min()), float(ok.top5_share_trained[ok.level == ok.level.min()].iloc[0])) if len(ok) else None
        txt.append(f"- **MDA (trained SAE, {size} units): " + (f"a = {mda[size][0]:g}** (top-5 margin share there {mda[size][1]:.3f})"
                                                                 if mda[size] else "no level reaches 80% detection.**"))
    for size, g in R.groupby("size"):
        okr = g[(g.det_random >= P["mda_rate"]) & (g.eligible_audits > 0)]
        txt.append(f"- Random-decoder SAE ({size}): " + (f"reaches 80% at a = {okr.level.min():g}" if len(okr) else "never reaches 80%"))
    if phase == 1:
        z = a[a.level == 0]
        fp = z.groupby(["size", "kind", "head"]).agg(flag_rate=("detected", "mean"), reliance_pass_rate=("reliance_pass_any", "mean"),
                                                     top5_share=("top5_share", "mean")).reset_index()
        txt += ["", "### False positives at a = 0 (share of audits flagging each head)", "", md(fp), ""]
    return txt, mda


def real_effect_sizes():
    rows = []
    for s in L["seeds"]:
        t = pd.read_csv(L["results"] / "attribution" / f"seed{s}" / "top_units.csv")
        t = t[t.target == "cbm_joint"]
        for (h, v), g in t.groupby(["head", "value"]):
            rows.append({"seed": s, "head": h, "value": v, "top5_share": g.share.sum()})
    return pd.DataFrame(rows).groupby("head").top5_share.agg(["mean", "min", "max"]).reset_index()


def report(phase):
    if phase == 1:
        txt = ["# LIDC planted-signal audit power study (SECONDARY, POST HOC)", "",
               "Pre-registered in `config.LIDC_PLANT` before anything ran. Primary results untouched. Train/val only; test never read.",
               "This is a calibration of our own audit on a planted signal. It is not a claim of a new method.", "",
               "## Phase 1: planted P independent of everything", ""]
        t, mda = section(1, P["levels"])
        txt += t
        es = real_effect_sizes()
        txt += ["", "### Real concepts (primary runs, cbm_joint): top-5 margin share vs the MDA", ""]
        lines = []
        for size, m in (mda or {}).items():
            if m is None:
                lines.append(f"- {size} units: no MDA, so no real-concept null can be called informative at this power.")
                continue
            for r in es.itertuples():
                verdict = ("below MDA effect: its null result is UNINFORMATIVE" if r.mean < m[1] else "at/above MDA effect: a null is informative")
                lines.append(f"- {size} units, {r.head}: top-5 share {r.mean:.3f} (range {r.min:.3f}-{r.max:.3f}) vs MDA share {m[1]:.3f} -> {verdict}")
        txt += [md(es.rename(columns={"mean": "top5_share_mean"})), ""] + lines + [
            "", "Note: the primary SAEs were chosen per backbone by the FVU rule (512 or 4096 units, l1 1e-3), so this comparison mixes sizes; "
                "read it against the MDA of the matching size.", ""]
    else:
        txt = ([(OUT / "report.md").read_text(encoding="utf-8"), ""] if REP is None else
               ["# LIDC planted-signal audit, phase 2 completed (POST HOC; chain 2026-11-28)", "",
                "Same config.LIDC_PLANT and rules as phase 1 (results/lidc/plant/report.md). Train/val only; test never read.", ""]) +               ["## Phase 2: shortcut arm (P = 1 for 80% of malignant, 20% of benign)", ""]
        t, mda = section(2, P["phase2_levels"])
        txt += t
        txt += ["", "Shortcut detected by the audit (head P detection rate >= 0.80, trained SAE): " +
                "; ".join(f"{s} units: {'yes, from a = %g' % m[0] if m else 'no level'}" for s, m in (mda or {}).items()), ""]
    dv = OUT / "DEVIATIONS.md"
    if phase == 1:
        txt += ["## Deviations", "", dv.read_text(encoding="utf-8") if dv.exists() else "none"]
    if REP is not None:
        nd = REP / "DEVIATIONS.md"
        txt += ["## Deviations (chain 2026-11-28)", "", nd.read_text(encoding="utf-8") if nd.exists() else "none"]
        REP.mkdir(parents=True, exist_ok=True); (REP / "report.md").write_text(chr(10).join(txt), encoding="utf-8")
        print(chr(10).join(txt[-60:])); return
    (OUT / "report.md").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt[-60:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cbm", "audit", "report"])
    ap.add_argument("--phase", type=int, default=1); ap.add_argument("--level", type=float); ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "cbm":
        train_cbm(a.phase, a.level, a.seed); extract(a.phase, a.level, a.seed)
    elif a.cmd == "audit":
        audit(a.phase, a.level, a.seed)
    else:
        report(a.phase)
