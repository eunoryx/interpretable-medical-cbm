"""FINAL TEST RUN (config.FINAL_TEST). The ONE read of the test split.

    python -m jobs.final_test --split val      # dry run: re-scores VAL with the same code; must match saved val numbers
    python -m jobs.final_test --freeze         # writes results/FINAL_TEST_FREEZE.md + freeze.json (hashes); no test read
    python -m jobs.final_test --split test     # refuses unless the freeze exists and every hash matches;
                                               # refuses if results/final_test/TEST_READ.log exists (one run only)
    python -m jobs.final_test --split test --crash-rerun   # only after a crash: same checkpoints, same code (hash-checked)

No training, no re-selection, no re-thresholding: the same metrics/thresholds as val (dx threshold p >= 0.5 for the binary
tasks, argmax for Derm7pt; concept argmax; AMP autocast as at val time). LIDC test masks (segmentation Dice) are built
with lidc.shape_masks.crop_mask, the same function as for train/val.
"""
import argparse
import hashlib
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

import config as C
from data import make_loader

warnings.filterwarnings("ignore")
FT = C.FINAL_TEST
OUT = FT["results"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def meta_hash(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = {k: v for k, v in ck.items() if k != "state_dict"}
    return hashlib.sha256(json.dumps(m, sort_keys=True, default=str).encode()).hexdigest()[:16], m


def bacc_masked(y, p):
    ok = y >= 0
    return balanced_accuracy_score(y[ok], p[ok]) if ok.sum() and len(set(y[ok])) > 1 else np.nan


# ================================================================== checkpoint list (frozen)
def items():
    L, S = C.LIDC, C.LIDC_SHAPE
    out = []
    for s in (0, 1, 2):
        out += [("lidc", "joint_lam0.1", s, L["ckpts"] / f"joint_lam0.1_seed{s}.pt"),
                ("lidc", "classifier", s, L["ckpts"] / f"classifier_seed{s}.pt"),
                ("lidc", "independent", s, L["ckpts"] / f"independent_seed{s}.pt"),
                ("lidc", "seg_b2_mu1", s, L["ckpts"] / "shape" / f"joint_lam0.1_seg2_mu1_seed{s}.pt"),
                ("derm7pt", "joint_lam0.1", s, C.CKPT_DIR / "cbm" / f"joint_lam0.1_seed{s}.pt"),
                ("derm7pt", "classifier", s, C.CKPT_DIR / f"classifier_lr0.0001_ep12_strong_seed{s}.pt"),
                ("derm7pt", "independent", s, C.CKPT_DIR / "cbm" / f"independent_seed{s}.pt")]
    for r in (0, 1, 2):
        for f in range(5):
            for n in ("joint_lam0.1", "joint_lam1", "joint_lam10", "classifier", "independent"):
                out.append(("breast", n, f"r{r}f{f}", C.BREAST["ckpts"] / f"r{r}f{f}" / f"{n}.pt"))
    return out


CODE = ["jobs/final_test.py", "config.py", "models.py", "data.py", "lidc/table.py", "lidc/train.py", "lidc/shape_seg.py",
        "lidc/shape_masks.py", "train_cbm.py", "breast/train.py", "breast/meta.py", "breast/data.py"]


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, model, seed, p in items():
        if not p.exists():
            rows.append({"dataset": ds, "model": model, "seed_or_fold": seed, "path": str(p), "status": "MISSING"}); continue
        mh, m = meta_hash(p)
        rows.append({"dataset": ds, "model": model, "seed_or_fold": seed, "path": str(p.relative_to(C.PROJECT_ROOT)),
                     "file_sha256": sha(p), "config_hash": mh, "epoch": m.get("epoch"), "seed": m.get("seed"), "status": "ok"})
    code = {c: sha(C.PROJECT_ROOT / c) for c in CODE}
    fz = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoints": rows, "code_sha256": code, "rules": FT["rules"]}
    (OUT / "freeze.json").write_text(json.dumps(fz, indent=1, default=str))
    df = pd.DataFrame(rows)
    txt = ["# FINAL TEST FREEZE", "", f"Written {fz['written']}, BEFORE any test data was read. Rules: `config.FINAL_TEST`.",
           "Full hashes: `results/final_test/freeze.json`. The test run refuses to start if any checkpoint or code hash differs.", "",
           "## Rules", ""] + [f"- {r}" for r in FT["rules"]] + ["", "## Code (sha256, first 16)", ""] + \
          [f"- `{c}` {h[:16]}" for c, h in code.items()] + ["", "## Checkpoints scored", "",
           "| dataset | model | seed / fold | path | epoch | config hash | file sha256 (first 16) | status |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        txt.append(f"| {r['dataset']} | {r['model']} | {r['seed_or_fold']} | `{r['path']}` | {r.get('epoch', '')} | "
                   f"{r.get('config_hash', '')} | {str(r.get('file_sha256', ''))[:16]} | {r['status']} |")
    txt += ["", "Plus the deterministic true-concepts -> logistic-regression references (refit with the same code and data as "
            "for val: LIDC/Derm7pt on train, BrEaST on each fold's inner train)."]
    (C.RESULTS_DIR / "FINAL_TEST_FREEZE.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print(f"frozen: {len(df)} checkpoints, missing {int((df.status != 'ok').sum())}")


def verify():
    fz = json.loads((OUT / "freeze.json").read_text())
    for c, h in fz["code_sha256"].items():
        if sha(C.PROJECT_ROOT / c) != h:
            sys.exit(f"REFUSED: code changed since freeze: {c}")
    for r in fz["checkpoints"]:
        if r["status"] == "ok" and sha(C.PROJECT_ROOT / r["path"]) != r["file_sha256"]:
            sys.exit(f"REFUSED: checkpoint changed since freeze: {r['path']}")
    return fz


# ================================================================== LIDC
def lidc(split):
    from lidc.table import CropDS, analysis, build_transform
    from lidc.train import dxm, fit_ref, load_backbone, onehot
    from lidc.shape_seg import SegCBM2
    L, S = C.LIDC, C.LIDC_SHAPE
    lab, kept, vocab = analysis(final=(split == "test"))
    tr0, _, _ = analysis()
    tr = lab[lab.split == "train"]
    assert list(tr.file) == list(tr0[tr0.split == "train"].file)
    ev = lab[lab.split == split].copy()
    cy = np.stack([ev[k + "_idx"].fillna(-1).to_numpy() for k in kept], 1).astype(int)
    n_unmapped = {k: int((cy[:, j] < 0).sum()) for j, k in enumerate(kept)}
    y = ev.label.to_numpy()
    loader = make_loader(CropDS(ev, build_transform(False)), 32, 0)
    rows = []

    @torch.no_grad()
    def run(model, kind):
        P, CP = [], []
        for x, _, _ in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                o = model(x.to(DEV))
            d = o if kind == "clf" else o[1]
            P.append(d.float().softmax(1)[:, 1].cpu())
            if kind != "clf":
                CP.append(torch.stack([l.argmax(1) for l in o[0]], 1).cpu())
        return torch.cat(P).numpy(), (torch.cat(CP).numpy() if CP else None)
    for s in (0, 1, 2):
        for name, nm in (("joint_lam0.1", f"joint_lam0.1_seed{s}"), ("classifier", f"classifier_seed{s}"), ("independent", f"independent_seed{s}")):
            model, ck = load_backbone(nm, DEV)
            p1, cp = run(model, "clf" if ck["mode"] == "clf" else "cbm")
            r = {"dataset": "lidc", "model": name, "seed": s, **dxm(y, p1)}
            if cp is not None:
                r.update({f"c_{k}": bacc_masked(cy[:, j], cp[:, j]) for j, k in enumerate(kept)})
            rows.append(r); del model; torch.cuda.empty_cache()
    lr = fit_ref(tr, kept, vocab)
    ok = (cy >= 0).all(1)
    rows.append({"dataset": "lidc", "model": "true_concepts_ref", "seed": "det",
                 **dxm(y[ok], lr.predict_proba(onehot(ev[ok], kept, vocab))[:, 1]), "n_excluded_unmapped": int((~ok).sum())})
    # ---- segmentation head (B2, mu = 1): malignancy + concepts + centre-slice Dice (as at val time)
    if split == "test":
        build_test_masks(ev)
    from lidc.shape_seg import JointAug, MaskDS
    mk = ev[[ (S["masks"] / f.replace(".npy", "_mask.npy")).exists() for f in ev.file]]
    ml = make_loader(MaskDS(mk, JointAug(False)), 32, 0)
    ym = mk.label.to_numpy()
    cym = np.stack([mk[k + "_idx"].fillna(-1).to_numpy() for k in kept], 1).astype(int)
    for s in (0, 1, 2):
        ck = torch.load(L["ckpts"] / "shape" / f"joint_lam0.1_seg2_mu1_seed{s}.pt", map_location=DEV, weights_only=False)
        model = SegCBM2(ck["concept_sizes"], pretrained=False); model.load_state_dict(ck["state_dict"]); model.eval().to(DEV)
        P, CP, inter, den = [], [], 0.0, 0.0
        with torch.no_grad():
            for x, _, _, m in ml:
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    lg, d, sg = model.forward_seg(x.to(DEV))
                P.append(d.float().softmax(1)[:, 1].cpu()); CP.append(torch.stack([l.argmax(1) for l in lg], 1).cpu())
                pb, tb = (torch.sigmoid(sg.float()[:, 1]) > 0.5).float().cpu(), (m[:, 1] > 0.5).float()
                inter += (pb * tb).sum().item(); den += (pb.sum() + tb.sum()).item()
        cp = torch.cat(CP).numpy()
        rows.append({"dataset": "lidc", "model": "seg_b2_mu1", "seed": s, **dxm(ym, torch.cat(P).numpy()),
                     **{f"c_{k}": bacc_masked(cym[:, j], cp[:, j]) for j, k in enumerate(kept)},
                     "dice_centre": 2 * inter / max(den, 1e-6), "n_with_mask": len(mk), "n_total": len(ev)})
        del model; torch.cuda.empty_cache()
    return rows, {"lidc_n": len(ev), "lidc_n_malignant": int(y.sum()), "lidc_unmapped_concept_values": n_unmapped}


def build_test_masks(ev):
    """Same function and checks as lidc.shape_masks.main, for the TEST nodules only (masks never model input)."""
    from lidc._compat import pl
    from lidc.shape_masks import crop_mask
    S = C.LIDC_SHAPE
    meta = pd.read_csv(C.LIDC["results"] / "data" / "crops_meta.csv").drop_duplicates(["patient_id", "series_uid", "nodule"], keep="last")
    t = ev.merge(meta[["patient_id", "series_uid", "nodule"]], on=["patient_id", "series_uid", "nodule"])
    bad, empty = [], 0
    for (pid, uid), g in t.groupby(["patient_id", "series_uid"]):
        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == uid).first()
        cl = scan.cluster_annotations(verbose=False)
        for n in g.itertuples():
            mp = S["masks"] / n.file.replace(".npy", "_mask.npy")
            if mp.exists():
                continue
            anns = cl[n.nodule]
            c = np.array([a.centroid for a in anns]).mean(0)
            if abs(c[0] - n.centroid_row) > 0.5 or abs(c[1] - n.centroid_col) > 0.5 or len(anns) != n.n_readers:
                bad.append(n.file); continue
            m = crop_mask(anns, n.centroid_row, n.centroid_col, json.loads(n.slice_z), float(n.pixel_spacing))
            empty += int(m[1].max() == 0)
            mp.parent.mkdir(parents=True, exist_ok=True); np.save(mp, m)
    (OUT / "test_masks.json").write_text(json.dumps({"cluster_mismatch_skipped": bad, "empty_centre_slice": empty}, indent=1))


# ================================================================== Derm7pt
def derm7pt(split):
    from data import DermDataset, build_transform, load_meta
    from models import load_cbm, load_classifier
    from train_cbm import HEADS, concept_index, fit_dx_on_concepts, onehot
    df = load_meta()
    tr = df[df.split == "train"].reset_index(drop=True)
    ev = df[df.split == split].reset_index(drop=True)
    cy = np.stack([ev[h].map({v: i for i, v in enumerate(C.CONCEPTS[h])}).fillna(-1).to_numpy() for h in HEADS], 1).astype(int)
    unseen = {h: int((cy[:, j] < 0).sum()) for j, h in enumerate(HEADS)}
    y = ev.label.to_numpy()
    loader = make_loader(DermDataset(ev, build_transform(train=False)), 32, 0)

    def m(prob):
        return {"dx_bal_acc": balanced_accuracy_score(y, prob.argmax(1)), "dx_acc": accuracy_score(y, prob.argmax(1)),
                "dx_auc": roc_auc_score(y, prob, multi_class="ovr", average="macro")}

    @torch.no_grad()
    def run(model, cbm):
        P, CP = [], []
        for x, _, _ in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                o = model(x.to(DEV))
            P.append((o[1] if cbm else o).float().softmax(1).cpu())
            if cbm:
                CP.append(torch.stack([l.argmax(1) for l in o[0]], 1).cpu())
        return torch.cat(P).numpy(), (torch.cat(CP).numpy() if cbm else None)
    rows = []
    for s in (0, 1, 2):
        for name, p, cbm in (("joint_lam0.1", C.CKPT_DIR / "cbm" / f"joint_lam0.1_seed{s}.pt", True),
                             ("classifier", C.CKPT_DIR / f"classifier_lr0.0001_ep12_strong_seed{s}.pt", False),
                             ("independent", C.CKPT_DIR / "cbm" / f"independent_seed{s}.pt", True)):
            model = (load_cbm if cbm else load_classifier)(p, DEV)
            prob, cp = run(model, cbm)
            r = {"dataset": "derm7pt", "model": name, "seed": s, **m(prob)}
            if cbm:
                r.update({f"c_{h}": bacc_masked(cy[:, j], cp[:, j]) for j, h in enumerate(HEADS)})
            rows.append(r); del model; torch.cuda.empty_cache()
    _, _, lr = fit_dx_on_concepts(tr)
    ok = (cy >= 0).all(1)
    rows.append({"dataset": "derm7pt", "model": "true_concepts_ref", "seed": "det", **{k: v for k, v in zip(
        ("dx_bal_acc", "dx_acc", "dx_auc"), [balanced_accuracy_score(y[ok], lr.predict(onehot(cy[ok]))),
                                             accuracy_score(y[ok], lr.predict(onehot(cy[ok]))),
                                             roc_auc_score(y[ok], lr.predict_proba(onehot(cy[ok])), multi_class="ovr", average="macro")])},
                 "n_excluded_unseen": int((~ok).sum())})
    return rows, {"derm7pt_n": len(ev), "derm7pt_unseen_concept_values": unseen}


# ================================================================== BrEaST
def breast(split):
    from breast.data import BreastDataset, build_transform
    from breast.meta import HEADS, concept_index, fold_parts, onehot
    from breast.train import dx_metrics, fit_true_concept_dx, load_backbone
    B = C.BREAST
    part = "outer_test" if split == "test" else "inner_val"
    rows, testable = [], []
    for r in (0, 1, 2):
        for f in range(5):
            p = fold_parts(r, f)
            tr, ev = p["inner_train"].copy(), p[part].copy()
            for d in (tr, ev):
                d["image_path"] = d["image"].map(lambda s: str(B["root"] / s))
            cy = concept_index(ev); y = ev.label.to_numpy()
            testable.append({"fold": f"r{r}f{f}", **{h: bool(all(min((cy[:, j] == v).sum(), (cy[:, j] != v).sum()) >= 10
                                                                    for v in range(1, len(B["concepts"][h]))))
                                                       for j, h in enumerate(HEADS)}})
            loader = make_loader(BreastDataset(ev, build_transform(False)), 32, 0)
            for n in ("joint_lam0.1", "joint_lam1", "joint_lam10", "classifier", "independent"):
                model, ck = load_backbone(r, f, n, DEV)
                P, CP = [], []
                with torch.no_grad():
                    for x, _, _ in loader:
                        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                            o = model(x.to(DEV))
                        d = o if ck["mode"] == "clf" else o[1]
                        P.append(d.float().softmax(1)[:, 1].cpu())
                        if ck["mode"] != "clf":
                            CP.append(torch.stack([l.argmax(1) for l in o[0]], 1).cpu())
                row = {"dataset": "breast", "model": n, "seed": f"r{r}f{f}", **dx_metrics(y, torch.cat(P).numpy())}
                if CP:
                    cp = torch.cat(CP).numpy()
                    row.update({f"c_{h}": balanced_accuracy_score(cy[:, j], cp[:, j]) for j, h in enumerate(HEADS)})
                rows.append(row); del model; torch.cuda.empty_cache()
            lr = fit_true_concept_dx(tr)
            rows.append({"dataset": "breast", "model": "true_concepts_ref", "seed": f"r{r}f{f}",
                         **dx_metrics(y, lr.predict_proba(onehot(cy))[:, 1])})
    return rows, {"breast_testable": testable}


# ================================================================== val reference numbers (saved files)
def saved_val():
    R = C.RESULTS_DIR; out = []
    for s in (0, 1, 2):
        for name, run in (("joint_lam0.1", f"joint_lam0.1_seed{s}"), ("classifier", f"classifier_seed{s}"), ("independent", f"independent_seed{s}")):
            out.append({**json.loads((R / "lidc" / "runs" / run / "result.json").read_text()), "dataset": "lidc", "model": name, "seed": s})
        j = json.loads((R / "lidc" / "shape" / "B_runs" / f"joint_lam0.1_seg2_mu1_seed{s}" / "result.json").read_text())
        out.append({**j, "dice_centre": j["val_dice_centre"], "dataset": "lidc", "model": "seg_b2_mu1", "seed": s})
    out.append({"dataset": "lidc", "model": "true_concepts_ref", "seed": "det", **json.loads((R / "lidc" / "runs" / "true_concept_reference.json").read_text())})
    d7 = pd.read_csv(R / "derm7pt" / "rescore" / "per_seed.csv")
    runs = pd.read_csv(R / "cbm" / "runs.csv")
    for r in d7.itertuples():
        nm = {"joint lam=0.1": "joint_lam0.1", "classifier": "classifier", "independent": "independent",
              "true concepts -> logreg": "true_concepts_ref"}.get(r.model)
        if nm is None:
            continue
        row = {"dataset": "derm7pt", "model": nm, "seed": r.seed if nm != "true_concepts_ref" else "det",
               "dx_bal_acc": r.bal_acc, "dx_acc": r.acc, "dx_auc": r.auc_macro_ovr}
        if nm in ("joint_lam0.1", "independent"):
            rr = runs[runs.run == (f"joint_lam0.1_seed{r.seed}" if nm == "joint_lam0.1" else f"independent_seed{r.seed}")].iloc[0]
            row.update({c: rr[c] for c in runs.columns if c.startswith("c_")})
        out.append(row)
    for r in (0, 1, 2):
        for f in range(5):
            d = R / "breast" / "runs" / f"r{r}f{f}"
            for n in ("joint_lam0.1", "joint_lam1", "joint_lam10", "classifier", "independent"):
                out.append({**json.loads((d / n / "result.json").read_text()), "dataset": "breast", "model": n, "seed": f"r{r}f{f}"})
            out.append({**json.loads((d / "true_concept_reference.json").read_text()), "dataset": "breast", "model": "true_concepts_ref", "seed": f"r{r}f{f}"})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"]); ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--crash-rerun", action="store_true"); ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if a.freeze:
        return freeze()
    log = OUT / "TEST_READ.log"
    if a.split == "test":
        fz = verify()
        if log.exists() and not a.crash_rerun:
            sys.exit("REFUSED: the test split has already been read (results/final_test/TEST_READ.log).")
        if any(r["status"] != "ok" for r in fz["checkpoints"]):
            sys.exit("REFUSED: a frozen checkpoint is missing.")
        with open(log, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} test split READ STARTED (crash_rerun={a.crash_rerun}); freeze {fz['written']}\n")
    dest = OUT if a.split == "test" else FT["dryrun_dir"]
    dest.mkdir(parents=True, exist_ok=True)
    rows, info = [], {}
    if a.split == "val" and a.check_only:
        rows = pd.read_csv(dest / "scores_val.csv").to_dict("records")
    for fn in (() if (a.split == "val" and a.check_only) else (derm7pt, lidc, breast)):
        r, i = fn(a.split); rows += r; info.update(i)
        pd.DataFrame(rows).to_csv(dest / f"scores_{a.split}.csv", index=False)
        print(fn.__name__, "scored", flush=True)
    if info:
        (dest / f"info_{a.split}.json").write_text(json.dumps(info, indent=1, default=str))
    if a.split == "val":                                        # dry-run check against the saved val numbers
        new = pd.DataFrame(rows); old = saved_val()
        key = ["dataset", "model", "seed"]
        new["seed"] = new.seed.astype(str); old["seed"] = old.seed.astype(str)
        mg = new.merge(old, on=key, suffixes=("_new", "_saved"))
        cols = [c[:-4] for c in mg.columns if c.endswith("_new") and c[:-4] + "_saved" in mg.columns]
        diffs = {c: float(np.nanmax(np.abs(pd.to_numeric(mg[c + "_new"], errors="coerce") - pd.to_numeric(mg[c + "_saved"], errors="coerce"))))
                 for c in cols}
        print("rows compared:", len(mg), "of", len(new)); print(json.dumps(diffs, indent=1))
        worst = {c: mg.loc[(pd.to_numeric(mg[c + "_new"], errors="coerce") - pd.to_numeric(mg[c + "_saved"], errors="coerce")).abs().idxmax(), key].tolist()
                 for c in cols if diffs[c] > 1e-6}
        print("rows with a difference > 1e-6:", worst)
        (dest / "dryrun_check.json").write_text(json.dumps({"rows_compared": len(mg), "max_abs_diff": diffs, "worst_rows": worst}, indent=1, default=str))
    else:
        with open(log, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} test split READ FINISHED; scores in results/final_test/scores_test.csv\n")


if __name__ == "__main__":
    main()
