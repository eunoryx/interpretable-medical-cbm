"""Chain job 6: SAE on layer4 spatial positions, planted-signal audit (config.LIDC_SPATIAL). Train/val only.
Resumable: features, SAE checkpoints and per-audit results are cached."""
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import config as C
from analyze_units import auc_matrix
from concept_attribution import margin_vec, softmax, unit_auc
from data import make_loader
from jobs.power import eligible
from lidc.plant import FT, OUT as POUT, P, PlantDS, load_cbm, matched_null_n, rname, table, unit_test
from models import SparseAutoencoder
from train_sae import FeatureNorm, evaluate as sae_eval, resample_dead
from utils import set_seed

S, SC = C.LIDC_SPATIAL, C.SAE
OUT, FD, CKD = S["results"], S["feats"], S["ckpts"]
THR = P["alpha"] / P["bonferroni_m"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def layer4(model, x):
    b = model.backbone
    x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
    return b.layer4(b.layer3(b.layer2(b.layer1(x))))            # (B, 512, 7, 7)


@torch.no_grad()
def extract(name, lab, ex, level):
    d = FD / name; d.mkdir(parents=True, exist_ok=True)
    if (d / "done.json").exists():
        return
    model, _ = load_cbm(name, DEV)
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    sets = {"train": PlantDS(tr.path, tr.planted, tr.label, tr.case_id, level, "eval"),
            "val": PlantDS(va.path, va.planted, va.label, va.case_id, level, "eval"),
            "extra_train": PlantDS(ex.path, ex.planted, np.zeros(len(ex), int), np.arange(len(ex)), level, "eval")}
    set_seed(0)
    for part, ds in sets.items():
        out = []
        for x, _, _ in make_loader(ds, C.FEAT["batch_size"], 0):
            out.append(layer4(model, x.to(DEV)).float().flatten(2).transpose(1, 2).cpu())   # (B, 49, 512)
        z = torch.cat(out).numpy()
        pooled = np.load(FT / name / f"{part}.npz")["feats"]
        err = np.abs(z.mean(1) - pooled).max()
        assert err < 1e-3 * (1 + np.abs(pooled).max()), f"{name} {part}: mean over positions != pooled features ({err})"
        np.save(d / f"{part}.npy", z.astype(np.float16))
    (d / "done.json").write_text(json.dumps({"check": "mean over positions == saved pooled features"}))


def train(xp, xv, d_hidden, l1, seed, kind, epochs, every):
    set_seed(seed)
    sae = SparseAutoencoder(SC["d_in"], d_hidden).to(DEV)
    if kind == "random":
        g = torch.Generator().manual_seed(10_000 + seed)
        with torch.no_grad():
            sae.dec.weight.copy_(torch.randn(SC["d_in"], d_hidden, generator=g).to(DEV)); sae.normalize_decoder()
        sae.dec.weight.requires_grad_(False)
    opt = torch.optim.Adam([p for p in sae.parameters() if p.requires_grad], lr=SC["lr"])
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    last = int(epochs * SC["resample_until"])
    for ep in range(1, epochs + 1):
        sae.train()
        perm = torch.randperm(len(xp), device=DEV, generator=gen)
        for i in range(0, len(perm), SC["batch_size"]):
            xb = xp[perm[i:i + SC["batch_size"]]]
            xh, a = sae(xb)
            loss = ((xh - xb) ** 2).mean() + l1 * a.sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if kind == "trained":
                sae.normalize_decoder()
        if kind == "trained" and SC["resample_dead"] and ep % every == 0 and ep <= last:
            sae.eval()
            with torch.no_grad():
                fires = sae_eval(sae, xp)["fires"]
            sub = xp[torch.randperm(len(xp), device=DEV, generator=gen)[:20000]]      # memory: error ranking on a 20k subsample
            resample_dead(sae, opt, sub, (fires == 0).nonzero().squeeze(1), gen)
    sae.eval()
    with torch.no_grad():
        ev = sae_eval(sae, xv)
    return sae, {"val_fvu": ev["fvu"], "val_l0": ev["l0"], "d_hidden": d_hidden, "l1": l1, "seed": seed, "kind": kind}


@torch.no_grad()
def img_acts(sae, norm, z):
    mx, mn = [], []
    for i in range(0, len(z), 64):
        x = torch.tensor(norm(z[i:i + 64].reshape(-1, z.shape[2]).astype(np.float32)), dtype=torch.float32, device=DEV)
        a = sae.encode(x).reshape(-1, z.shape[1], sae.enc.out_features)
        mx.append(a.max(1).values.cpu()); mn.append(a.mean(1).cpu())
    return torch.cat(mx).numpy().astype(np.float64), torch.cat(mn).numpy().astype(np.float64)


def audit_one(sae, norm, Z, W, b, tr, va, kept, vocab):
    rng = np.random.default_rng(C.SEED)
    (mx_tr, mn_tr), (mx_va, mn_va) = img_acts(sae, norm, Z["train"]), img_acts(sae, norm, Z["val"])
    units, p95 = unit_test(mx_tr, mx_va, tr, va, kept, vocab, rng)
    trk = (units.passes & (units.best_label == "planted=1")).to_numpy()
    s = np.asarray(norm.state()["scale"], dtype=np.float64)
    SD = s[:, None] * sae.dec.weight.detach().cpu().numpy().astype(np.float64)
    ytr, yva = tr.planted.to_numpy().astype(np.int8), va.planted.to_numpy().astype(np.int8)
    g, _ = margin_vec(W, b, 1)
    imp = (mn_tr * (SD.T @ g)).mean(0)
    top = np.array([int(t) for t in np.argsort(-imp)[:S["top_k"]] if imp[t] > 0])
    fires = (mx_tr > 0).mean(0); alive = fires > 0
    f_va = np.load(FT / tr.attrs["run"] / "val.npz")["feats"].astype(np.float64)
    lv = f_va @ W.T + b; M = W @ SD
    ava = unit_auc(mx_va, yva); auc0 = roc_auc_score(yva, softmax(lv)[:, 1])
    ns = matched_null_n(top, fires, alive, rng, P["n_null"])
    real, null = ava[top].mean(), ava[ns].mean(1)

    def score(u2):
        lg = lv[None] - np.einsum("nbk,vbk->bnv", mn_va[:, u2], M[:, u2])
        pp = softmax(lg.reshape(-1, lg.shape[-1])).reshape(lg.shape)[..., 1]
        return auc_matrix(rankdata(pp.T, axis=0), yva[:, None])[0]
    drop = auc0 - score(top[None])[0]
    nd = np.concatenate([auc0 - score(ns[i:i + 250]) for i in range(0, len(ns), 250)])
    p_auc = (1 + (null >= real).sum()) / (1 + len(null)); p_ab = (1 + (nd >= drop).sum()) / (1 + len(nd))
    tracks = bool(trk[top].any()); rel = bool(p_auc <= THR and p_ab <= THR)
    return {"tracks": tracks, "reliance": rel, "detected": tracks and rel, "any_unit_tracks": bool(trk.any()),
            "n_tracking_units": int(trk.sum()), "p_auc": p_auc, "p_ablation": p_ab, "ablation_drop_auc": drop,
            "top5_share": float(imp[top].sum() / imp[imp > 0].sum()), "shuffle_p95": p95, "top_units": " ".join(map(str, top))}


def main():
    OUT.mkdir(parents=True, exist_ok=True); CKD.mkdir(parents=True, exist_ok=True)
    el = eligible(); el = el[el.eligible]
    lab, ex, kept, vocab = table(1)
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    j = kept.index("planted")
    rows_sel, rows_aud = [], []
    for e in el.itertuples():
        name = rname(1, e.level, e.cbm_seed); tr.attrs["run"] = name
        extract(name, lab, ex, e.level)
        Z = {p: np.load(FD / name / f"{p}.npy") for p in ("train", "val", "extra_train")}
        n_pooled = sum(len(np.load(FT / name / f"{p}.npz")["feats"]) for p in ("train", "train_aug", "extra_train"))
        pool = np.concatenate([Z["train"].reshape(-1, 512), Z["extra_train"].reshape(-1, 512)]).astype(np.float32)
        norm = FeatureNorm(pool, SC["normalize"])
        xp = torch.tensor(norm(pool), dtype=torch.float32, device=DEV); xv = torch.tensor(norm(Z["val"].reshape(-1, 512).astype(np.float32)), dtype=torch.float32, device=DEV)
        del pool
        epochs = int(round(SC["epochs"] * n_pooled / len(xp))); every = max(1, int(round(SC["resample_every"] * epochs / SC["epochs"])))
        cbm, _ = load_cbm(name)
        W, b = cbm.heads[j].weight.detach().numpy().astype(np.float64), cbm.heads[j].bias.detach().numpy().astype(np.float64)
        for size in S["sizes"]:
            sel = []
            for l1 in SC["l1_sweep"]:
                f = CKD / name / f"sweep_d{size}_l1_{l1:g}.json"
                if f.exists():
                    sel.append(json.loads(f.read_text())); continue
                sae, info = train(xp, xv, size, l1, 0, "trained", epochs, every)
                f.parent.mkdir(parents=True, exist_ok=True)
                torch.save(sae.state_dict(), CKD / name / f"trained_d{size}_l1_{l1:g}_s0.pt")
                info.update(epochs=epochs, n_pool_vectors=len(xp)); f.write_text(json.dumps(info)); sel.append(info)
                del sae; torch.cuda.empty_cache()
            sd = pd.DataFrame(sel); sd["run"] = name; rows_sel.append(sd)
            ok = sd[sd.val_fvu <= S["max_val_fvu"]]
            if not len(ok):
                print(name, size, "no l1 passes the FVU rule; not audited", flush=True); continue
            l1 = float(ok.sort_values("val_l0").iloc[0].l1)
            for kind in ("trained", "random"):
                for ss in S["sae_seeds"]:
                    res = OUT / "audits" / f"{name}_{kind}_d{size}_s{ss}.json"
                    if res.exists():
                        rows_aud.append(json.loads(res.read_text())); continue
                    ckp = CKD / name / f"{kind}_d{size}_l1_{l1:g}_s{ss}.pt"
                    sae = SparseAutoencoder(SC["d_in"], size).to(DEV)
                    if ckp.exists():
                        sae.load_state_dict(torch.load(ckp, map_location=DEV)); sae.eval(); info = {}
                    else:
                        sae, info = train(xp, xv, size, l1, ss, kind, epochs, every); torch.save(sae.state_dict(), ckp)
                    with torch.no_grad():
                        ev = sae_eval(sae, xv)
                    r = {"run": name, "level": e.level, "cbm_seed": e.cbm_seed, "size": size, "kind": kind, "sae_seed": ss,
                         "l1": l1, "val_fvu": ev["fvu"], "val_l0": ev["l0"],
                         **audit_one(sae, norm, Z, W, b, tr, va, kept, vocab)}
                    res.parent.mkdir(parents=True, exist_ok=True); res.write_text(json.dumps(r, default=float)); rows_aud.append(r)
                    print(name, kind, size, ss, "detected" if r["detected"] else "-", flush=True)
                    del sae; torch.cuda.empty_cache()
        del xp, xv; torch.cuda.empty_cache()
    sel = pd.concat(rows_sel); sel.to_csv(OUT / "selection.csv", index=False)
    A = pd.DataFrame(rows_aud); A.to_csv(OUT / "per_audit.csv", index=False)
    sp = A.groupby(["size", "kind"]).agg(audits=("detected", "size"), any_unit_tracks=("any_unit_tracks", "mean"), tracks=("tracks", "mean"),
                                         reliance=("reliance", "mean"), detected=("detected", "mean"), val_fvu=("val_fvu", "mean"),
                                         top5_share=("top5_share", "mean")).reset_index()
    pw = pd.read_csv(C.LIDC_POWER["results"] / "per_audit.csv")
    pw = pw[pw.k == 5].groupby(["size", "kind"]).agg(pooled_tracks=("tracks", "mean"), pooled_reliance=("reliance", "mean"),
                                                     pooled_detected=("detected", "mean")).reset_index()
    cmp_ = sp.merge(pw, on=["size", "kind"], how="left"); cmp_.to_csv(OUT / "rates_vs_pooled.csv", index=False)
    tab = lambda d: "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n" + "".join(
        "| " + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r) + " |\n" for r in d.itertuples(index=False))
    chosen = sel[sel.val_fvu <= S["max_val_fvu"]].sort_values("val_l0").groupby(["run", "d_hidden"]).head(1)[["run", "d_hidden", "l1", "val_fvu", "val_l0", "epochs", "n_pool_vectors"]]
    txt = ["# Planted-signal audit with an SAE on layer4 spatial positions (ADDED ANALYSIS, post hoc; chain job 6)", "",
           "**Setup.** The plan is in `config.LIDC_SPATIAL`, written before running. Train/val only; test not read.",
           "- CBMs: the eligible phase-1 runs, a=0.16 seed 0 and a=0.32 seeds 0-2.",
           "- SAE vectors: the 7×7 = 49 layer4 positions of each training and extra-pool image (the 30 augmented views are left out because of RAM).",
           "- Unit activation per image: max over positions (unit test and AUC null). Margin attribution and ablation use the mean over positions, which is exact.",
           "- Top-5 units, Bonferroni 0.05/39, same definitions as phase 1. The pooled numbers are the phase-1 audits at k=5.", "",
           "## l1 chosen per CBM and size (sparsest val L0 with val FVU <= 0.20, trained SAE seed 0)", "", tab(chosen), "",
           "## Detection of head P: spatial SAE vs pooled SAE (rate over 4 CBMs × 3 SAE seeds = 12 audits)", "", tab(cmp_), ""]
    for r in cmp_.itertuples():
        txt.append(f"- {r.size} units, {r.kind}: spatial {r.detected:.2f} vs pooled {r.pooled_detected:.2f} "
                   f"(tracks {r.tracks:.2f} vs {r.pooled_tracks:.2f}; reliance {r.reliance:.2f} vs {r.pooled_reliance:.2f})")
    t = cmp_.set_index(["size", "kind"])
    for size in S["sizes"]:
        if (size, "trained") in t.index and (size, "random") in t.index:
            d1, d0 = t.loc[(size, "trained"), "detected"], t.loc[(size, "random"), "detected"]
            txt.append(f"- {size} units: trained {'beats' if d1 > d0 else 'does not beat'} random ({d1:.2f} vs {d0:.2f}); "
                       f"the 0.80 target is {'reached' if d1 >= 0.80 else 'not reached'}.")
    (OUT / "report.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
