"""LIDC SHAPE part B (GPU): joint CBM (lambda fixed = chosen 0.1) + auxiliary segmentation head on ResNet layer3,
trained on the reader-fraction masks; no mask at inference. mu in {0.1, 1}, 3 seeds, 30 epochs, smoothed val-score
epoch pick; mu = max mean val score over seeds. Pre-registered in config.LIDC_SHAPE. Test never read.

    python -m lidc.shape_seg          # resumable: finished runs are skipped
"""
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import Dataset
from torchvision import transforms as T

import config as C
from data import make_loader
from lidc.table import Clamp01, Norm, analysis
from lidc.train import CW_CAP, cidx, dxm
from models import ConceptBottleneck
from train_classifier import smoothed_pick
from utils import set_seed

L, S = C.LIDC, C.LIDC_SHAPE
CFG = L["train"]
OUT, CK = S["results"] / "B_runs", L["ckpts"] / "shape"
NW = 4


class SegCBM(ConceptBottleneck):
    def __init__(self, sizes, pretrained=True):
        super().__init__(sizes, 2, pretrained=pretrained)
        self.seg = nn.Conv2d(256, 3, 1)

    def forward_seg(self, x):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        l3 = b.layer3(b.layer2(b.layer1(x)))
        f = torch.flatten(b.avgpool(b.layer4(l3)), 1)
        logits = self.concept_logits(f)
        seg = F.interpolate(self.seg(l3), size=(S["b_out"], S["b_out"]), mode="bilinear", align_corners=False)
        return logits, self.dx(self.probs(logits)), seg


class SegCBM2(SegCBM):
    """B2 (post-hoc): FPN-style decoder on layer1/2/3 -> 3 maps at 56x56 (config.LIDC_SHAPE b2_*)."""

    def __init__(self, sizes, pretrained=True):
        super().__init__(sizes, pretrained)
        c = S["b2_channels"]
        self.lat = nn.ModuleList([nn.Conv2d(n, c, 1) for n in (64, 128, 256)])
        self.seg = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c, 3, 1))

    def forward_seg(self, x):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        l1 = b.layer1(x); l2 = b.layer2(l1); l3 = b.layer3(l2)
        f = torch.flatten(b.avgpool(b.layer4(l3)), 1)
        logits = self.concept_logits(f)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        p = self.lat[2](l3)
        p = self.lat[1](l2) + up(p, l2)
        p = self.lat[0](l1) + up(p, l1)
        return logits, self.dx(self.probs(logits)), self.seg(p)


class JointAug:
    """Same geometric transform for image and mask; intensity jitter on the image only."""

    def __init__(self, train):
        a = L["aug"]
        self.train = train
        self.geo = T.Compose([T.RandomHorizontalFlip(a["hflip_p"]), T.RandomVerticalFlip(a["vflip_p"]),
                              T.RandomRotation(a["rotation_deg"]),
                              T.RandomResizedCrop(L["img_size"], scale=a["rrc_scale"], ratio=a["rrc_ratio"], antialias=True)])
        self.col = T.Compose([T.ColorJitter(brightness=a["brightness"], contrast=a["contrast"]), Clamp01()])
        self.norm = Norm()

    def __call__(self, x, m):
        if self.train:
            z = self.geo(torch.cat([x, m]))
            x, m = self.col(z[:3]), z[3:].clamp(0, 1)
        return self.norm(x), m


class MaskDS(Dataset):
    def __init__(self, df, t):
        self.paths, self.mpaths = df.path.tolist(), [str(S["masks"] / f.replace(".npy", "_mask.npy")) for f in df.file]
        self.labels, self.ids, self.t = df.label.to_numpy(), df.case_id.to_numpy(), t

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(self.paths[i]).astype(np.float32))
        m = torch.from_numpy(np.load(self.mpaths[i]).astype(np.float32) / 100)
        x, m = self.t(x, m)
        return x, int(self.labels[i]), int(self.ids[i]), F.avg_pool2d(m[None], L["img_size"] // S["b_out"])[0]


def seg_loss(s, t):
    s = s.float()
    p = torch.sigmoid(s)
    dice = 1 - (2 * (p * t).sum((2, 3)) + 1) / (p.sum((2, 3)) + t.sum((2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(s, t) + dice.mean()


@torch.no_grad()
def evaluate(model, loader, dev, amp, lut, kept):
    model.eval()
    ys, ps, cy, cp, inter, den = [], [], [], [], 0.0, 0.0
    for x, y, cid, m in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits, d, s = model.forward_seg(x.to(dev))
        cy.append(lut[cid.to(dev)].cpu()); cp.append(torch.stack([l.argmax(1) for l in logits], 1).cpu())
        ys.append(y); ps.append(d.float().softmax(1)[:, 1].cpu())
        pb, tb = (torch.sigmoid(s.float()[:, 1]) > 0.5).float().cpu(), (m[:, 1] > 0.5).float()
        inter += (pb * tb).sum().item(); den += (pb.sum() + tb.sum()).item()
    r = dxm(torch.cat(ys).numpy(), torch.cat(ps).numpy())
    cy, cp = torch.cat(cy).numpy(), torch.cat(cp).numpy()
    cb = {f"c_{k}": balanced_accuracy_score(cy[:, j], cp[:, j]) for j, k in enumerate(kept)}
    r.update(cb); r["concept_bal_acc_mean"] = float(np.mean(list(cb.values())))
    r["score"] = 0.5 * (r["dx_bal_acc"] + r["concept_bal_acc_mean"])
    r["val_dice_centre"] = 2 * inter / max(den, 1e-6)
    return r


def train_one(mu, seed, variant="b"):
    lam = S["b_lambda"]
    name = f"joint_lam{lam:g}_seg{'' if variant == 'b' else '2'}_mu{mu:g}_seed{seed}"
    out, ck = OUT / name, CK / f"{name}.pt"
    if (out / "result.json").exists() and ck.exists():
        print(f"{name}: done, skipping"); return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True); ck.parent.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = CFG["amp"] and dev == "cuda"
    lab, kept, vocab = analysis()
    assert set(lab.split) <= {"train", "val"}
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    sizes = [len(vocab[k]) for k in kept]
    cnt = np.bincount(tr.label, minlength=2)
    dx_w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=dev)
    lut = torch.as_tensor(cidx(lab, kept)).to(dev)
    assert (lab.case_id.to_numpy() == np.arange(len(lab))).all()
    tl = make_loader(MaskDS(tr, JointAug(True)), CFG["batch_size"], NW, shuffle=True, seed=seed)
    vl = make_loader(MaskDS(va, JointAug(False)), CFG["batch_size"], NW, seed=seed)
    model = (SegCBM if variant == "b" else SegCBM2)(sizes).to(dev)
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
    log = []
    for ep in range(1, CFG["epochs"] + 1):
        model.train(); t0, s_l, s_s, n = time.time(), 0.0, 0.0, 0
        for x, y, cid, m in tl:
            x, y, m = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits, d, s = model.forward_seg(x); ct = lut[cid.to(dev)]
                lc = sum(ces[j](l.float(), ct[:, j]) for j, l in enumerate(logits))
                ls = seg_loss(s, m)
                loss = ce_dx(d.float(), y) + lam * lc + mu * ls
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            s_l += loss.item() * len(y); s_s += ls.item() * len(y); n += len(y)
        r = evaluate(model, vl, dev, amp, lut, kept)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp / f"ep{ep}.pt")
        log.append({"epoch": ep, "train_loss": s_l / n, "train_seg_loss": s_s / n, **r, "sec": time.time() - t0})
    i, sm_s, sm = smoothed_pick([r["score"] for r in log], CFG["smooth_window"])
    for r, v in zip(log, sm):
        r["score_smoothed"], r["picked"] = v, r["epoch"] == i + 1
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    meta = {"mode": "joint+seg", "variant": variant, "lam": lam, "mu": mu, "seed": seed, "epoch": i + 1, "select_smoothed": sm_s,
            "concepts": kept, "vocab": vocab, "concept_sizes": sizes}
    torch.save({"state_dict": torch.load(tmp / f"ep{i + 1}.pt", weights_only=True), **meta}, ck)
    for p in tmp.glob("ep*.pt"):
        p.unlink()
    tmp.rmdir()
    res = {"run": name, **meta, **{k: v for k, v in log[i].items() if k not in ("epoch", "sec", "picked", "score_smoothed")}}
    (out / "result.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"{name}: epoch {i + 1} | dx bal {res['dx_bal_acc']:.3f} auc {res['dx_auc']:.3f} | concept "
          f"{res['concept_bal_acc_mean']:.3f} | dice {res['val_dice_centre']:.3f}", flush=True)
    return res


def main(variant="b"):
    t0 = time.time()
    P = variant.upper()
    res = [train_one(mu, s, variant) for mu in S["b_mu_grid"] for s in L["seeds"]]
    df = pd.DataFrame(res)
    sw = df.groupby("mu").score.agg(["mean", "std"]).reset_index()
    mu = float(sw.loc[sw["mean"].idxmax(), "mu"])
    (S["results"] / f"{P}_chosen_mu.json").write_text(json.dumps({"mu": mu, "rule": "max mean val score over seeds",
                                                               "sweep": sw.to_dict("records")}, indent=2))
    lam = S["b_lambda"]
    base = pd.DataFrame([json.loads((L["results"] / "runs" / f"joint_lam{lam:g}_seed{s}" / "result.json").read_text())
                         for s in L["seeds"]]).set_index("seed")
    ch = df[df.mu == mu].set_index("seed").loc[base.index]
    rows = []
    for col in ["dx_bal_acc", "dx_auc", "concept_bal_acc_mean"] + [f"c_{k}" for k in ch.concepts.iloc[0]]:
        g = ch[col].to_numpy() - base[col].to_numpy()
        rows.append({"metric": col, "primary": col[2:] in S["primary_concepts"], "main_joint": f"{base[col].mean():.3f} ± {base[col].std():.3f}",
                     f"joint+seg mu={mu:g}": f"{ch[col].mean():.3f} ± {ch[col].std():.3f}", "gain_mean": g.mean(),
                     "seeds_better": int((g > 0).sum()),
                     "improves": bool((g > 0).all() and g.mean() >= S["min_gain"]) if col.startswith("c_") else None})
    sm = pd.DataFrame(rows)
    sm.to_csv(S["results"] / f"{P}_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\nchosen mu {mu:g} (sweep {sw.round(4).to_dict('records')}); val dice (centre slice) "
          f"{ch.val_dice_centre.mean():.3f}\n" + sm.round(3).to_string(index=False))
    if variant == "b2":
        dice = float(ch.val_dice_centre.mean())
        ok = dice >= S["b2_min_dice"]
        (S["results"] / "B2_gate.json").write_text(json.dumps({"mean_val_dice_centre": dice, "min": S["b2_min_dice"], "pass": ok}))
        print(f"B2 sanity gate (Dice >= {S['b2_min_dice']}): {'PASS' if ok else 'FAIL - concept numbers not interpreted'} ({dice:.3f})")
    (S["results"] / f"{P}_timing.json").write_text(json.dumps({"minutes": (time.time() - t0) / 60}))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="b", choices=["b", "b2"])
    main(ap.parse_args().variant)
