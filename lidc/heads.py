"""LIDC concept-head improvement study (POST HOC / SECONDARY; pre-registered in config.LIDC_HEADS). VAL only.

    python -m lidc.heads ceiling              # 0. reader ceiling
    python -m lidc.heads train --variant V1   # V1..V5, or COMBO (resumable: finished runs are skipped)
    python -m lidc.heads decide               # apply the decision rule -> decision.json (+ combo spec)
    python -m lidc.heads report               # results/lidc/heads/report.md
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.models import ResNet18_Weights, resnet18, resnet50

import config as C
from data import make_loader
from lidc.meta_all import rhu
from lidc.table import Clamp01, Norm, analysis, grouping
from lidc.train import CW_CAP, cidx, dxm
from train_classifier import smoothed_pick
from utils import set_seed

L, H = C.LIDC, C.LIDC_HEADS
CFG = L["train"]
OUT, CK = H["results"], H["ckpts"]
NW = 4
DEV_NOTES = OUT / "DEVIATIONS.md"
# Chain 2026-11-28: HEADS_REPORT_DIR redirects decision.json / report.md / new deviation notes to a NEW folder, so the
# existing heads results files are never changed. Unset = original behaviour.
REP = Path(os.environ["HEADS_REPORT_DIR"]) if os.environ.get("HEADS_REPORT_DIR") else OUT
OLD_DEV_NOTES = DEV_NOTES
if REP != OUT:
    DEV_NOTES = REP / "DEVIATIONS.md"


def note(txt):
    REP.mkdir(parents=True, exist_ok=True)
    old = DEV_NOTES.read_text(encoding="utf-8") if DEV_NOTES.exists() else "# DEVIATIONS (LIDC heads study)\n"
    if txt not in old:
        DEV_NOTES.write_text(old + f"\n- {time.strftime('%Y-%m-%d %H:%M')}: {txt}\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------- grouping helpers
def gmap(maps, k, v):
    m = maps[k]
    if v in m:
        return m[v]
    keys = sorted(m)
    near = min(keys, key=lambda a: (abs(a - v), a))
    return m[near]


def reader_values(row, k, maps):
    """Individual readers' grouped ratings for concept k (calcification: 1 if rating != 6)."""
    r = json.loads(row[f"{k}_ratings"])
    if k == "calcification":
        return [gmap(maps, k, int(v != 6)) for v in r]
    return [gmap(maps, k, int(v)) for v in r]


def consensus(raw, k):
    if k == "calcification":
        return int(sum(v != 6 for v in raw) >= len(raw) / 2)
    return rhu(float(np.median(raw)))


# ----------------------------------------------------------------------------------------------- 0. ceiling
def ceiling():
    lab, kept, vocab = analysis()
    maps, _, _ = grouping()
    va = lab[lab.split == "val"]
    note("Reader ceiling: LIDC reader identities are not linked across nodules, so 'each radiologist' = each "
         "annotation of a nodule; all (reader, nodule) pairs are pooled into one balanced accuracy per concept.")
    unm = {k: sorted({int(v) for s in va[f"{k}_ratings"] for v in json.loads(s)} - set(maps[k]))
           for k in kept if k != "calcification"}
    if any(unm.values()):
        note(f"Reader ceiling / V4: individual rating values absent from the grouping maps were mapped like the "
             f"nearest mapped value (pre-declared): {unm}")
    rows = []
    for k in kept:
        y, p = [], []
        for _, r in va.iterrows():
            raw = [int(v) for v in json.loads(r[f"{k}_ratings"])]
            if len(raw) < 3:
                continue
            for i in range(len(raw)):
                others = raw[:i] + raw[i + 1:]
                own = int(raw[i] != 6) if k == "calcification" else raw[i]
                y.append(gmap(maps, k, consensus(others, k))); p.append(gmap(maps, k, own))
        rows.append({"concept": k, "reader_ceiling_bal_acc": balanced_accuracy_score(y, p), "n_pairs": len(y)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reader_ceiling.csv", index=False)
    print(df.round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------- data
class Prep:
    """Optional central field of view (mm) and output size, applied to the stored 64 mm / 224 crop."""

    def __init__(self, fov_mm, size):
        self.fov, self.size = fov_mm, size

    def __call__(self, x):
        if self.fov < L["crop_mm"]:
            n = x.shape[-1]; c = int(round(n * self.fov / L["crop_mm"])); a = (n - c) // 2
            x = x[:, a:a + c, a:a + c]
        if x.shape[-1] != self.size:
            x = F.interpolate(x[None], size=(self.size, self.size), mode="bilinear", align_corners=False)[0]
        return x


def build_transform(train, size):
    if not train:
        return Norm()
    a = L["aug"]
    return T.Compose([T.RandomHorizontalFlip(a["hflip_p"]), T.RandomVerticalFlip(a["vflip_p"]),
                      T.RandomRotation(a["rotation_deg"]),
                      T.RandomResizedCrop(size, scale=a["rrc_scale"], ratio=a["rrc_ratio"], antialias=True),
                      T.ColorJitter(brightness=a["brightness"], contrast=a["contrast"]), Clamp01(), Norm()])


class DS(Dataset):
    def __init__(self, df, prep, t):
        self.paths, self.labels, self.ids, self.prep, self.t = df.path.tolist(), df.label.to_numpy(), df.case_id.to_numpy(), prep, t

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = self.prep(torch.from_numpy(np.load(self.paths[i]).astype(np.float32)))
        return self.t(x), int(self.labels[i]), int(self.ids[i])


# ----------------------------------------------------------------------------------------------- model
def radimagenet_resnet50():
    m = resnet50(weights=None)
    m.fc = nn.Identity()
    sd = torch.load(H["radimagenet_weights"], map_location="cpu", weights_only=True)
    sd = dict(sd)
    for k in [k for k in sd if k.endswith(".bias") and ("conv" in k or "downsample.0" in k)]:
        bn = k.replace("conv", "bn").replace(".bias", "") if "conv" in k else k.replace("downsample.0.bias", "downsample.1")
        sd[bn + ".running_mean"] = sd[bn + ".running_mean"] - sd.pop(k)       # BN(x + b) == BN'(x) with mu' = mu - b
    for layer in (m.layer2, m.layer3, m.layer4):                               # Keras: stride on the first 1x1 conv
        layer[0].conv1.stride, layer[0].conv2.stride = (2, 2), (1, 1)
    m.load_state_dict(sd, strict=True)
    return m


class HeadsCBM(nn.Module):
    def __init__(self, sizes, kept, backbone="r18", coral=()):
        super().__init__()
        if backbone == "r18":
            self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1); self.backbone.fc = nn.Identity(); d = 512
        else:
            self.backbone = radimagenet_resnet50(); d = 2048
        self.feat_dim, self.sizes, self.kept = d, list(sizes), list(kept)
        self.coral = [k in coral for k in kept]
        self.heads = nn.ModuleList([nn.Linear(d, 1, bias=False) if c else nn.Linear(d, s) for s, c in zip(sizes, self.coral)])
        self.thr = nn.ParameterList([nn.Parameter(torch.arange(s - 1, dtype=torch.float32) - (s - 2) / 2) if c
                                     else nn.Parameter(torch.zeros(0)) for s, c in zip(sizes, self.coral)])
        self.dx = nn.Linear(sum(sizes), 2)

    def features(self, x):
        return self.backbone(x)

    def concept_out(self, f):
        """list of raw outputs: CE heads -> class logits; CORAL heads -> K-1 cumulative logits (y > k)."""
        return [h(f) if not c else h(f) - t for h, c, t in zip(self.heads, self.coral, self.thr)]

    def class_probs(self, outs):
        ps = []
        for o, c in zip(outs, self.coral):
            o = o.float()
            if not c:
                ps.append(o.softmax(1)); continue
            cum = torch.sigmoid(o)                                             # P(y > k), k = 0..K-2
            ext = torch.cat([torch.ones_like(cum[:, :1]), cum, torch.zeros_like(cum[:, :1])], 1)
            ps.append((ext[:, :-1] - ext[:, 1:]).clamp_min(0))
        return ps

    def predict(self, outs):
        return [(torch.sigmoid(o.float()) > 0.5).sum(1) if c else o.argmax(1) for o, c in zip(outs, self.coral)]

    def forward(self, x):
        outs = self.concept_out(self.features(x))
        return outs, self.dx(torch.cat(self.class_probs(outs), 1))


# ----------------------------------------------------------------------------------------------- variants
def spec(variant):
    """{fov, size, coral, soft, backbone} for a variant, or the combination from decision.json."""
    base = {"fov": L["crop_mm"], "size": L["img_size"], "coral": False, "soft": False, "backbone": "r18"}
    parts = json.loads((REP / "decision.json").read_text())["combo"] if variant == "COMBO" else [variant]
    for v in parts:
        if v == "V1": base["fov"] = H["v1_fov_mm"]
        if v == "V2": base["size"] = H["v2_size"]
        if v == "V3": base["coral"] = True
        if v == "V4": base["soft"] = True
        if v == "V5": base["backbone"] = "r50_radimagenet"
    return base


def soft_targets(lab, kept, vocab, maps):
    """n x sum(K): per concept, distribution of individual readers' grouped ratings over vocab[k]."""
    blocks = []
    for k in kept:
        idx = {v: i for i, v in enumerate(vocab[k])}
        M = np.zeros((len(lab), len(vocab[k])), np.float32)
        for r, (_, row) in enumerate(lab.iterrows()):
            for v in reader_values(row, k, maps):
                M[r, idx[v]] += 1
        blocks.append(M / M.sum(1, keepdims=True))
    return np.concatenate(blocks, 1)


def probe_batch(sp, sizes, kept, dev, amp=True):
    if dev != "cuda":
        return H["batch_probe"][-1]
    for bs in H["batch_probe"]:
        try:
            torch.cuda.empty_cache()
            m = HeadsCBM(sizes, kept, sp["backbone"], H["ordinal"] if sp["coral"] else ()).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4); sc = torch.amp.GradScaler("cuda", enabled=amp)
            x = torch.randn(bs, 3, sp["size"], sp["size"], device=dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                outs, d = m(x); loss = d.float().sum() + sum(o.float().sum() for o in outs)
            sc.scale(loss).backward(); sc.step(opt); sc.update()
            del m, opt, x, outs, d, loss; torch.cuda.empty_cache()
            return bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    raise RuntimeError("no batch size fits")


@torch.no_grad()
def evaluate(model, loader, dev, amp, lut, kept):
    model.eval()
    ys, ps, cy, cp = [], [], [], []
    for x, y, cid in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            outs, d = model(x.to(dev))
        cy.append(lut[cid.to(dev)].cpu()); cp.append(torch.stack(model.predict(outs), 1).cpu())
        ys.append(y); ps.append(d.float().softmax(1)[:, 1].cpu())
    r = dxm(torch.cat(ys).numpy(), torch.cat(ps).numpy())
    cy, cp = torch.cat(cy).numpy(), torch.cat(cp).numpy()
    cb = {f"c_{k}": balanced_accuracy_score(cy[:, j], cp[:, j]) for j, k in enumerate(kept)}
    r.update(cb); r["concept_bal_acc_mean"] = float(np.mean(list(cb.values())))
    r["score"] = 0.5 * (r["dx_bal_acc"] + r["concept_bal_acc_mean"])
    return r


def train_one(variant, seed):
    name = f"{variant}_seed{seed}"
    out, ck = OUT / "runs" / name, CK / f"{name}.pt"
    if (out / "result.json").exists() and ck.exists():
        print(f"{name}: done, skipping"); return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True); ck.parent.mkdir(parents=True, exist_ok=True)
    sp = spec(variant)
    set_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = CFG["amp"] and dev == "cuda"
    if variant == "V5" and "v5_rerun" in H:                    # pre-declared one-time fp32 rerun (config)
        amp = H["v5_rerun"]["amp"]
        if dev == "cuda":
            torch.cuda.set_per_process_memory_fraction(H.get("v5_chain", H["v5_rerun"])["gpu_mem_fraction"])
    lab, kept, vocab = analysis()
    assert set(lab.split) <= {"train", "val"}
    maps, _, _ = grouping()
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    sizes = [len(vocab[k]) for k in kept]
    lam = H["baseline_lambda"]
    cnt = np.bincount(tr.label, minlength=2)
    dx_w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=dev)
    lut = torch.as_tensor(cidx(lab, kept)).to(dev)
    assert (lab.case_id.to_numpy() == np.arange(len(lab))).all()
    soft = torch.as_tensor(soft_targets(lab, kept, vocab, maps)).to(dev) if sp["soft"] else None
    bs = probe_batch(sp, sizes, kept, dev, amp)
    micro = bs
    if variant == "V5" and "v5_chain" in H and bs != CFG["batch_size"]:   # chain: accumulate to the same effective batch
        micro, bs = bs, CFG["batch_size"]
        note(f"{name}: micro-batch {micro} with gradient accumulation to the effective batch {bs} (chain rule, config v5_chain)")
    elif bs != CFG["batch_size"]:
        note(f"{name}: batch size {bs} (pre-declared probe {H['batch_probe']}; {CFG['batch_size']} did not fit)")
    set_seed(seed)
    prep = Prep(sp["fov"], sp["size"])
    nw = H["v5_rerun"]["num_workers"] if variant == "V5" and "v5_rerun" in H else NW
    tl = make_loader(DS(tr, prep, build_transform(True, sp["size"])), bs, nw, shuffle=True, seed=seed)
    vl = make_loader(DS(va, prep, build_transform(False, sp["size"])), bs, nw, seed=seed)
    model = HeadsCBM(sizes, kept, sp["backbone"], H["ordinal"] if sp["coral"] else ()).to(dev)
    dx_ids = {id(p) for p in model.dx.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in dx_ids], "lr": CFG["lr"]},
                             {"params": list(model.dx.parameters()), "lr": C.CBM["dx_lr"]}], weight_decay=CFG["weight_decay"])
    ci = cidx(tr, kept); W = []
    for j, k in enumerate(sizes):
        c = np.bincount(ci[:, j], minlength=k).astype(np.float64); assert (c > 0).all()
        W.append(torch.tensor(np.minimum(c.sum() / (k * c), CW_CAP), dtype=torch.float32, device=dev))
    offs = np.r_[0, np.cumsum(sizes)]

    def concept_loss(outs, cid):
        ct = lut[cid]; tot = 0.0
        for j, (o, c) in enumerate(zip(outs, model.coral)):
            o = o.float(); w = W[j]
            t = soft[cid, offs[j]:offs[j + 1]] if soft is not None else F.one_hot(ct[:, j], sizes[j]).float()
            if c:                                                   # CORAL: BCE on y > k; soft -> P_readers(y > k)
                cum_t = torch.stack([t[:, k + 1:].sum(1) for k in range(sizes[j] - 1)], 1)
                sw = (t * w).sum(1, keepdim=True)                   # sample weight = class weight (soft-averaged)
                tot = tot + (F.binary_cross_entropy_with_logits(o, cum_t, reduction="none") * sw).sum() / (sw.sum() * (sizes[j] - 1))
            else:                                                   # weighted (soft) CE, normalised like nn.CrossEntropyLoss
                lp = o.log_softmax(1)
                tot = tot + -(t * w * lp).sum() / (t * w).sum()
        return tot

    steps = len(tl); total, warm = CFG["epochs"] * steps, CFG["warmup_epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp); ce_dx = nn.CrossEntropyLoss(weight=dx_w)
    tmp = CK / "_tmp" / name; tmp.mkdir(parents=True, exist_ok=True)
    logp = out / "train_log_partial.csv"
    log = pd.read_csv(logp).to_dict("records") if logp.exists() else []
    start = len(log) + 1
    if start > 1:                                                   # resume from the last finished epoch
        st = torch.load(tmp / "last.pt", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); torch.set_rng_state(st["rng"])
        print(f"{name}: resuming at epoch {start}", flush=True)
    for ep in range(start, CFG["epochs"] + 1):
        model.train(); t0, s_l, n = time.time(), 0.0, 0
        for x, y, cid in tl:
            x, y, cid = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), cid.to(dev)
            opt.zero_grad(set_to_none=True)
            for i0 in range(0, len(y), micro):
                xs, ys_, cs = x[i0:i0 + micro], y[i0:i0 + micro], cid[i0:i0 + micro]
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    outs, d = model(xs)
                    loss = ce_dx(d.float(), ys_) + lam * concept_loss(outs, cs)
                scaler.scale(loss * len(ys_) / len(y)).backward()
                s_l += loss.item() * len(ys_); n += len(ys_)
            scaler.step(opt); scaler.update(); sched.step()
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
    meta = {"variant": variant, "spec": sp, "lam": lam, "seed": seed, "epoch": i + 1, "batch_size": bs,
            "select_smoothed": sm_s, "concepts": kept, "vocab": vocab, "concept_sizes": sizes}
    torch.save({"state_dict": torch.load(tmp / f"ep{i + 1}.pt", weights_only=True), **meta}, ck)
    for p in tmp.glob("*.pt"):
        p.unlink()
    tmp.rmdir(); logp.unlink()
    res = {"run": name, **meta, **{k: v for k, v in log[i].items() if k not in ("epoch", "sec", "picked", "score_smoothed")}}
    (out / "result.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"{name}: epoch {i + 1} bs {bs} | dx bal {res['dx_bal_acc']:.3f} auc {res['dx_auc']:.3f} | concept "
          f"{res['concept_bal_acc_mean']:.3f}", flush=True)
    return res


# ----------------------------------------------------------------------------------------------- decision / report
def baseline():
    return pd.DataFrame([json.loads((L["results"] / "runs" / f"joint_lam{H['baseline_lambda']:g}_seed{s}" / "result.json").read_text())
                         for s in L["seeds"]]).set_index("seed")


def judge(variant):
    p = [OUT / "runs" / f"{variant}_seed{s}" / "result.json" for s in L["seeds"]]
    if not all(x.exists() for x in p):
        return None
    v = pd.DataFrame([json.loads(x.read_text()) for x in p]).set_index("seed")
    b = baseline().loc[v.index]
    _, kept, _ = analysis()
    imp = {}
    for k in kept:
        g = v[f"c_{k}"] - b[f"c_{k}"]
        imp[k] = {"gain_mean": float(v[f"c_{k}"].mean() - b[f"c_{k}"].mean()), "seeds_better": int((g > 0).sum()),
                  "improves": bool(v[f"c_{k}"].mean() - b[f"c_{k}"].mean() >= H["min_gain"] and (g > 0).sum() >= H["min_seeds_better"])}
    n_weak = sum(imp[k]["improves"] for k in H["weak"])
    dx_drop = float(b.dx_bal_acc.mean() - v.dx_bal_acc.mean())
    return {"variant": variant, "concepts": imp, "n_weak_improved": n_weak, "dx_drop": dx_drop,
            "success": bool(n_weak >= H["min_weak_improved"] and dx_drop <= H["max_dx_drop"])}


def decide():
    js = {v: judge(v) for v in H["variants"]}
    skipped = [v for v, j in js.items() if j is None]
    combo = [v for v, j in js.items() if j and j["success"]]
    d = {"judgements": js, "skipped_or_missing": skipped, "combo": combo,
         "combo_rule": "every variant passing the overall rule (not chosen by looking at results)"}
    REP.mkdir(parents=True, exist_ok=True); (REP / "decision.json").write_text(json.dumps(d, indent=2))
    print("successes:", combo or "none", "| missing:", skipped)


def report():
    lab, kept, vocab = analysis()
    ceil = pd.read_csv(OUT / "reader_ceiling.csv").set_index("concept")
    b = baseline()
    d = json.loads((REP / "decision.json").read_text())
    variants = ["baseline"] + H["variants"] + (["COMBO"] if d["combo"] else [])
    ms = lambda s: f"{s.mean():.3f} ± {s.std():.3f}"
    rows, dxr = [], []
    for v in variants:
        if v == "baseline":
            df = b.reset_index()
        else:
            p = [OUT / "runs" / f"{v}_seed{s}" / "result.json" for s in L["seeds"]]
            if not all(x.exists() for x in p):
                rows.append({"variant": v, **{k: "not run" for k in kept}}); continue
            df = pd.DataFrame([json.loads(x.read_text()) for x in p])
        j = d["judgements"].get(v) if v != "COMBO" else judge("COMBO")
        r = {"variant": v}
        for k in kept:
            mark = ""
            if j:
                mark = " ✔" if j["concepts"][k]["improves"] else ""
            r[k] = ms(df[f"c_{k}"]) + mark
        rows.append(r)
        dxr.append({"variant": v, "malignancy_bal_acc": ms(df.dx_bal_acc), "malignancy_auc": ms(df.dx_auc),
                    "weak_concepts_improved": "-" if not j else j["n_weak_improved"],
                    "dx_drop_vs_baseline": "-" if not j else f"{j['dx_drop']:+.3f}",
                    "SUCCESS": "-" if not j else ("YES" if j["success"] else "no")})
    rows.append({"variant": "reader ceiling", **{k: f"{ceil.loc[k, 'reader_ceiling_bal_acc']:.3f}" for k in kept}})
    tab = pd.DataFrame(rows)
    succ = [v for v in H["variants"] if d["judgements"].get(v) and d["judgements"][v]["success"]]
    def md(x):
        try:
            return x.to_markdown(index=False)
        except ImportError:                              # tabulate may not be installed
            return "```\n" + x.to_string(index=False) + "\n```"
    txt = ["# LIDC concept-head improvement study (POST HOC / SECONDARY; VAL only, test never read)", "",
           "Pre-registered in `config.LIDC_HEADS` before anything ran. The primary LIDC results are unchanged.",
           "Baseline = main joint CBM, lambda 0.1, 3 seeds. Values are mean ± sd val balanced accuracy over seeds vs the consensus label.",
           "✔ = improves (mean >= baseline + 0.03 AND better in >= 2/3 seeds).",
           "SUCCESS = >= 2 of the 5 weak concepts improved AND malignancy bal acc drop <= 0.02.", "",
           "## Concept heads", "", md(tab), "", "## Malignancy", "", md(pd.DataFrame(dxr)), "",
           "## Verdict", "",
           (f"Variants that pass the overall rule: **{', '.join(succ)}**." if succ else
            "**Nothing passes the rule.** No variant improves at least 2 of the 5 weak concepts by >= 0.03 "
            "(in >= 2/3 seeds) without losing more than 0.02 malignancy balanced accuracy."),
           f"Combination run: {', '.join(d['combo']) if d['combo'] else 'none (no variant passed)'}.", "",
           "## Per-concept gains vs baseline (mean over seeds; seeds better)", ""]
    g = []
    for v in variants[1:]:
        j = d["judgements"].get(v) if v != "COMBO" else judge("COMBO")
        if j:
            g.append({"variant": v, **{k: f"{j['concepts'][k]['gain_mean']:+.3f} ({j['concepts'][k]['seeds_better']}/3)" for k in kept}})
    txt += [md(pd.DataFrame(g)) if g else "(none)", ""]
    sae = OUT / "sae_note.md"
    txt += ["## SAE / units / attribution", "", sae.read_text(encoding="utf-8") if sae.exists() else
            "Not run: no variant was a success (pre-declared: these stages run only for a successful variant).", ""]
    txt += ["## Deviations", "", OLD_DEV_NOTES.read_text(encoding="utf-8") if OLD_DEV_NOTES.exists() else "none", ""]
    if DEV_NOTES != OLD_DEV_NOTES and DEV_NOTES.exists():
        txt += ["## Deviations (chain 2026-11-28)", "", DEV_NOTES.read_text(encoding="utf-8"), ""]
    (REP / "report.md").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ceiling", "train", "decide", "report"])
    ap.add_argument("--variant")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "ceiling":
        ceiling()
    elif a.cmd == "train":
        for s in L["seeds"]:
            train_one(a.variant, s)
    elif a.cmd == "decide":
        decide()
    else:
        report()
