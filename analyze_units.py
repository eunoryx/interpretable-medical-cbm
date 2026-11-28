"""Study 1, step 4: post-hoc analysis of SAE units. Read-only with respect to every model.

    python analyze_units.py --run-name "preliminary_train+aug30" --label "preliminary (train+aug30 only)"

Reads features/train.npz and features/val.npz only (test is never opened), the SAE
checkpoint (default checkpoints/sae_best.pt) and meta.csv (for image paths in the grids).

For each unit and each checklist label (full one-vs-rest values, and grouped absent-vs-present):
  AUC between the unit's activation and the label, on train. Labels with fewer than
  ANALYSIS.min_positives positives (or negatives) in a split are skipped for that split.
Per unit, the best-matching label is chosen on TRAIN, and that same (unit, label) pair is
then scored on VAL. A shuffled-label control repeats the whole search with permuted labels.

Outputs go to results/units/<run-name>/ and an existing folder is never overwritten.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import rankdata

import config as C
from backbones import CLASSIFIER, Backbone, get
from data import checklist_targets, load_meta
from models import SparseAutoencoder
from utils import fmt

A = C.ANALYSIS


# ---------------------------------------------------------------- data
def load_split(name, bb: Backbone = CLASSIFIER):
    assert name in ("train", "val"), "the unit analysis never reads test"
    d = np.load(bb.feat_dir / f"{name}.npz", allow_pickle=True)
    if str(d["classifier"]) != bb.stamp:
        raise ValueError(f"{name}.npz was made with {d['classifier']}, not {bb.stamp}")
    df = pd.DataFrame({c: d[c] for c in C.CHECKLIST})
    df["case_num"], df["label"] = d["case_num"], d["label"]
    return d["feats"], df


@torch.no_grad()
def activations(sae_ckpt, feats):
    n = sae_ckpt["norm"]
    sae = SparseAutoencoder(C.SAE["d_in"], sae_ckpt["d_hidden"])
    sae.load_state_dict(sae_ckpt["state_dict"])
    sae.eval()
    z = (feats - n["mean"]) / n["scale"]
    return sae.encode(torch.tensor(z, dtype=torch.float32)).numpy()


def label_sets(tr_df, va_df):
    """{set_name: {label: (y_train, y_val)}}; full = every checklist value, grouped = present/absent."""
    t_tr, t_va = checklist_targets(tr_df), checklist_targets(va_df)
    keys = sorted(set(t_tr) | set(t_va))
    get = lambda t, k, n: t.get(k, np.zeros(n, dtype=np.int8))
    both = {k: (get(t_tr, k, len(tr_df)), get(t_va, k, len(va_df))) for k in keys}
    full = {k: v for k, v in both.items() if "=" in k}
    grouped = {k: v for k, v in both.items() if k.endswith(":present")}
    grouped["blue_whitish_veil=present"] = both["blue_whitish_veil=present"]   # already binary
    return {"full": full, "grouped": grouped}


def valid(y):
    p = int(y.sum())
    return p >= A["min_positives"] and len(y) - p >= A["min_positives"]


# ---------------------------------------------------------------- AUC
def auc_matrix(ranks, Y):
    """ranks: n x U (column-wise ranks of activations, ties averaged); Y: n x L binary.
    Returns L x U AUCs (Mann-Whitney), direction: high activation -> positive."""
    P = Y.sum(0).astype(float)
    N = len(Y) - P
    S = Y.T.astype(float) @ ranks
    return (S - (P * (P + 1) / 2)[:, None]) / (P * N)[:, None]


def best_match(auc_tr, auc_va, alive):
    """Per unit: argmax train AUC over labels; val AUC of the same pair."""
    best = np.argmax(auc_tr, axis=0)
    u = np.arange(auc_tr.shape[1])
    tr = np.where(alive, auc_tr[best, u], np.nan)
    va = np.where(alive, auc_va[best, u], np.nan)
    return best, tr, va


def analyse_set(name, labels, R_tr, R_va, alive, rng):
    names = [k for k, (ytr, _) in labels.items() if valid(ytr)]          # valid on train
    Ytr = np.stack([labels[k][0] for k in names], 1)
    Yva = np.stack([labels[k][1] for k in names], 1)
    va_ok = np.array([valid(labels[k][1]) for k in names])

    auc_tr = auc_matrix(R_tr, Ytr)
    auc_va = np.where(va_ok[:, None], auc_matrix(R_va, Yva), np.nan)   # NaN if label too rare on val
    best, tr_best, va_best = best_match(auc_tr, auc_va, alive)
    units = pd.DataFrame({"unit": np.arange(len(alive)), "set": name,
                          "best_label": np.array(names)[best], "train_auc": tr_best, "val_auc": va_best})
    units.loc[~alive, "best_label"] = "(never fires on train)"

    # Shuffled-label control: same search, labels permuted (train and val independently).
    ctrl = []
    for _ in range(A["n_shuffles"]):
        a_tr = auc_matrix(R_tr, Ytr[rng.permutation(len(Ytr))])
        a_va = np.where(va_ok[:, None], auc_matrix(R_va, Yva[rng.permutation(len(Yva))]), np.nan)
        _, t, v = best_match(a_tr, a_va, alive)
        ctrl.append({"max_train_auc": np.nanmax(t), "median_unit_best_train_auc": np.nanmedian(t),
                     "n_train_ge": int(np.nansum(t >= A["holds_up_auc"])),
                     "max_val_auc": np.nanmax(v), "n_holds_up": int(np.nansum(v >= A["holds_up_auc"]))})
    return units, pd.DataFrame(ctrl), auc_tr, names


def dx_context(R_tr, tr_df):
    """Info only: each unit's best one-vs-rest AUC against the DIAGNOSIS (train). Checklist
    items correlate with diagnosis, so a unit can match a checklist item through diagnosis."""
    Y = np.stack([(tr_df["label"].to_numpy() == i).astype(np.int8) for i in range(len(C.CLASSES))], 1)
    auc = auc_matrix(R_tr, Y)
    return np.array(C.CLASSES)[auc.argmax(0)], auc.max(0)


# ---------------------------------------------------------------- grids
def save_grids(act_tr, tr_df, units_full, units_grp, out, label):
    meta = load_meta().set_index("case_num")
    out.mkdir(parents=True, exist_ok=True)
    fires = (act_tr > 0).sum(0)
    strength = act_tr.sum(0) / np.maximum(fires, 1)          # mean activation where the unit fires
    eligible = (fires > 0) & (fires / len(act_tr) <= A["grid_max_fire_frac"])
    cand = np.where(eligible)[0]
    order = cand[np.argsort(-strength[cand])][:A["n_units_grid"]]
    print(f"grids: {eligible.sum()} of {len(fires)} units fire on <= {A['grid_max_fire_frac']:.0%} of train; "
          f"plotting top {len(order)} by mean activation when firing")
    k = A["top_k_images"]
    rows = []
    for rank, u in enumerate(order, 1):
        top = np.argsort(-act_tr[:, u])[:k]
        top = top[act_tr[top, u] > 0]                         # only images where the unit fires
        fig, axes = plt.subplots(4, 5, figsize=(15, 8.6))
        for ax, i in zip(axes.flat, top):
            cn = int(tr_df["case_num"].iloc[i])
            m = meta.loc[cn]
            assert m["split"] == "train"
            img = Image.open(m["image_path"]).convert("RGB")
            img.thumbnail((300, 200))
            ax.imshow(img)
            ax.set_title(f"case {cn} | {m['label_name']} | a={act_tr[i, u]:.2f}", fontsize=8)
            ax.axis("off")
        for ax in axes.flat[len(top):]:
            ax.axis("off")
        f, g = units_full.loc[u], units_grp.loc[u]
        fig.suptitle(f"{label.upper()} - unit {u} (rank {rank} by mean activation when firing = {strength[u]:.2f}; fires on "
                     f"{fires[u]}/{len(act_tr)} train)\n"
                     f"full: {f.best_label}  train AUC {f.train_auc:.2f} / val AUC {f.val_auc:.2f}    "
                     f"grouped: {g.best_label}  train AUC {g.train_auc:.2f} / val AUC {g.val_auc:.2f}",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out / f"rank{rank:02d}_unit{u:04d}.png", dpi=80)
        plt.close(fig)
        rows.append({"rank": rank, "unit": int(u), "mean_act_when_firing": strength[u],
                     "fires_train": int(fires[u]), "fire_frac_train": fires[u] / len(act_tr),
                     "case_nums_top20": " ".join(str(int(tr_df['case_num'].iloc[i])) for i in top)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def sae_source(pool, d_hidden, l1, bb: Backbone = CLASSIFIER):
    """The sweep's own checkpoint file (sae_best.pt is an alias that later sweeps replace)."""
    p = bb.sae_ckpts(pool) / f"sae_d{int(d_hidden)}_l1_{float(l1):g}.pt"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def redo_grids(a):
    """Regenerate grids/ of an existing run. The previous grids are kept in grids_prev_<n>/."""
    out = C.RESULTS_DIR / "units" / a.run_name
    info = json.loads((out / "run_info.json").read_text())
    if info["run"] != a.label:
        raise ValueError(f"label mismatch: run was '{info['run']}'")
    bb = get(info.get("backbone", "classifier"))
    ck = torch.load(sae_source(info["sae_pool"], info["sae_d_hidden"], info["sae_l1"], bb),
                    map_location="cpu", weights_only=False)
    f_tr, tr_df = load_split("train", bb)
    act_tr = activations(ck, f_tr)
    full = pd.read_csv(out / "units_full.csv").set_index("unit", drop=False)
    grp = pd.read_csv(out / "units_grouped.csv").set_index("unit", drop=False)
    g = out / "grids"
    if g.exists():
        n = 1
        while (out / f"grids_prev_{n}").exists():
            n += 1
        g.rename(out / f"grids_prev_{n}")
        print(f"previous grids moved to {out / f'grids_prev_{n}'}")
    idx = save_grids(act_tr, tr_df, full, grp, g, a.label)
    idx.insert(0, "run", a.label)
    idx.to_csv(g / "index.csv", index=False)
    print(fmt(idx.drop(columns=["run", "case_nums_top20"]).head(50)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae", default=str(C.CKPT_DIR / "sae_best.pt"),
                    help="SAE checkpoint; its backbone (Study 1 classifier or a CBM) is read from it")
    ap.add_argument("--run-name", required=True, help="folder under results/units/")
    ap.add_argument("--label", required=True, help="text stamped on every output")
    ap.add_argument("--grids-only", action="store_true",
                    help="redo only the grids of an existing run (reads its units_*.csv; other files untouched)")
    a = ap.parse_args()
    if a.grids_only:
        return redo_grids(a)

    out = C.RESULTS_DIR / "units" / a.run_name
    if out.exists():
        raise FileExistsError(f"{out} exists; pick another --run-name (outputs are never overwritten)")
    out.mkdir(parents=True)
    rng = np.random.default_rng(C.SEED)

    ck = torch.load(a.sae, map_location="cpu", weights_only=False)
    bb = get(ck.get("backbone", "classifier"))
    if ck["classifier"] != bb.stamp:
        raise ValueError(f"SAE stamp {ck['classifier']} does not match backbone {bb.name}")
    f_tr, tr_df = load_split("train", bb)
    f_va, va_df = load_split("val", bb)
    act_tr, act_va = activations(ck, f_tr), activations(ck, f_va)
    alive = (act_tr > 0).any(0)
    # Ranks per unit (ties averaged; all the zeros of a ReLU unit share one rank).
    R_tr, R_va = rankdata(act_tr, axis=0), rankdata(act_va, axis=0)

    sets = label_sets(tr_df, va_df)
    lab_rows = [{"set": s, "label": k, "train_pos": int(ytr.sum()), "val_pos": int(yva.sum()),
                 "used_train": valid(ytr), "used_val": valid(yva)}
                for s, d in sets.items() for k, (ytr, yva) in d.items()]
    labels_df = pd.DataFrame(lab_rows)

    dx_best, dx_auc = dx_context(R_tr, tr_df)
    results, controls, summary = {}, {}, []
    thr = A["holds_up_auc"]
    for s, labels in sets.items():
        units, ctrl, _, _ = analyse_set(s, labels, R_tr, R_va, alive, rng)
        units["fires_train"] = (act_tr > 0).sum(0)
        units["fires_val"] = (act_va > 0).sum(0)
        units["best_dx_train"], units["dx_auc_train"] = dx_best, dx_auc
        units.insert(0, "run", a.label)
        results[s], controls[s] = units, ctrl
        hu = units[units.val_auc >= thr]
        summary.append({
            "set": s,
            "labels_used_train": int(labels_df.query("set == @s").used_train.sum()),
            "units_alive": int(alive.sum()),
            "max_train_auc": units.train_auc.max(),
            f"n_train_auc>={thr}": int((units.train_auc >= thr).sum()),
            f"n_val_auc>={thr} (holds up)": len(hu),
            "max_val_auc": units.val_auc.max(),
            "ctrl_max_train_auc_mean": ctrl.max_train_auc.mean(),
            "ctrl_max_train_auc_p95": ctrl.max_train_auc.quantile(0.95),
            "ctrl_max_train_auc_max": ctrl.max_train_auc.max(),
            f"ctrl_n_train>={thr}_mean": ctrl.n_train_ge.mean(),
            "ctrl_n_holds_up_mean": ctrl.n_holds_up.mean(),
            "ctrl_n_holds_up_p95": ctrl.n_holds_up.quantile(0.95),
            "ctrl_n_holds_up_max": ctrl.n_holds_up.max(),
            "ctrl_max_val_auc_p95": ctrl.max_val_auc.quantile(0.95),
        })
        units.to_csv(out / f"units_{s}.csv", index=False)
        ctrl.insert(0, "run", a.label)
        ctrl.to_csv(out / f"shuffle_control_{s}.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.insert(0, "run", a.label)
    summary.to_csv(out / "summary.csv", index=False)
    labels_df.insert(0, "run", a.label)
    labels_df.to_csv(out / "labels_used.csv", index=False)

    grid_index = save_grids(act_tr, tr_df, results["full"].set_index("unit", drop=False),
                            results["grouped"].set_index("unit", drop=False), out / "grids", a.label)
    grid_index.insert(0, "run", a.label)
    grid_index.to_csv(out / "grids" / "index.csv", index=False)

    info = {"run": a.label, "backbone": bb.name, "sae": str(Path(a.sae).resolve()),
            "sae_source": str(sae_source(ck.get("pool"), ck["d_hidden"], ck["l1"], bb)), "sae_d_hidden": ck["d_hidden"], "sae_l1": ck["l1"],
            "sae_pool": ck.get("pool"), "classifier": bb.stamp, "splits_read": ["train", "val"],
            "analysis_config": A, "seed": C.SEED}
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    (out / "README.txt").write_text(
        f"{a.label.upper()}\n\nBackbone: {bb.name} ({bb.stamp})\n"
        f"SAE: d_hidden={ck['d_hidden']}, l1={ck['l1']:g}, pool={ck.get('pool')}\n"
        "Train-only search, val check, shuffled-label control. Test set not read.\n"
        + ("These results are preliminary and are expected to be superseded by the HAM10000 run.\n"
           if "preliminary" in a.label.lower() else ""))

    # ------------------------------------------------ print
    print(f"\n##### {a.label.upper()}  ->  {out}")
    print(f"backbone {bb.name} | SAE d_hidden={ck['d_hidden']} l1={ck['l1']:g} pool={ck.get('pool')} | units alive on train: {alive.sum()}")
    for s in sets:
        used = labels_df.query("set == @s")
        print(f"\n{s} labels used on train: {used.used_train.sum()} of {len(used)}; "
              f"of those, usable on val: {(used.used_train & used.used_val).sum()}")
        skipped = used[~used.used_train | ~used.used_val]
        if len(skipped):
            print("  skipped (<%d pos or neg):" % A["min_positives"],
                  ", ".join(f"{r.label} [{'train' if not r.used_train else 'val'} {r.train_pos if not r.used_train else r.val_pos}]"
                            for r in skipped.itertuples()))
    print("\n##### SUMMARY (real vs shuffled-label control, %d shuffles)" % A["n_shuffles"])
    print(fmt(summary.drop(columns="run").T.reset_index().rename(columns={"index": "metric", 0: "full", 1: "grouped"})))
    for s in sets:
        u = results[s].sort_values("val_auc", ascending=False)
        u = u[u.val_auc >= thr]
        print(f"\n##### {s}: units with val AUC >= {thr} (best label chosen on train)")
        if u.empty:
            print("  none")
        else:
            print(fmt(u[["unit", "best_label", "train_auc", "val_auc", "fires_train", "best_dx_train", "dx_auc_train"]].head(25)))
            print(f"  by label: {u.best_label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
