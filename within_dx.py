"""Study 1, step 4b: does a unit track its checklist label beyond the diagnosis?

    python within_dx.py --run-name ham10000

For every (unit, label) pair that holds up in results/units/<run-name>/ (val AUC >= holds_up_auc,
label chosen on train), and every diagnosis class with >= min_positives positives and negatives
for that label in the split, computes the AUC of the unit's activation vs the label using only
images of that diagnosis. Train and val are reported separately, each with:
  - a 95% stratified bootstrap interval (positives and negatives resampled separately);
  - a within-diagnosis permutation control (label shuffled inside the diagnosis): null p95, one-sided p.
A second control reruns the whole search (best label on train -> val check) with labels shuffled
within each diagnosis. That keeps every diagnosis-label link and breaks only the link beyond diagnosis,
so it shows how many units would "hold up" from diagnosis alone.

Reads features/train.npz and features/val.npz only (test is never opened).
Writes results/units/<run-name>/within_dx/ and refuses to overwrite it.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

import config as C
from analyze_units import (activations, auc_matrix, best_match, label_sets, load_split, sae_source,
                           valid)
from backbones import get
from utils import fmt

A = C.ANALYSIS


def auc_from_ranks(r, pos_mask):
    p = pos_mask.sum(-1)
    q = pos_mask.shape[-1] - p
    return ((r * pos_mask).sum(-1) - p * (p + 1) / 2) / (p * q)


def boot_ci(x, y, rng, B):
    """Stratified bootstrap of AUC: resample positives and negatives separately."""
    xp, xn = x[y == 1], x[y == 0]
    s = np.concatenate([rng.choice(xp, (B, len(xp))), rng.choice(xn, (B, len(xn)))], 1)
    mask = np.zeros(s.shape[1], dtype=bool)
    mask[:len(xp)] = True
    aucs = auc_from_ranks(rankdata(s, axis=1), mask[None, :])
    return np.percentile(aucs, [2.5, 97.5])


def perm_null(x, y, rng, B):
    """AUCs with the label permuted inside this diagnosis subset (ranks of x are fixed)."""
    r = rankdata(x)
    pos = np.stack([rng.permutation(y) for _ in range(B)]).astype(bool)
    return auc_from_ranks(r[None, :], pos)


def within_dx_table(pairs, splits, rng):
    rows = []
    for pr in pairs.itertuples():
        for split, (act, dx, labels) in splits.items():
            x_all = act[:, pr.unit]
            y_all = labels[pr.set][pr.label][0 if split == "train" else 1]
            for d, dname in enumerate(C.CLASSES):
                m = dx == d
                x, y = x_all[m], y_all[m].astype(np.int8)
                n_pos = int(y.sum())
                row = {"unit": pr.unit, "set": pr.set, "label": pr.label, "split": split, "diagnosis": dname,
                       "n": int(m.sum()), "n_pos": n_pos, "n_neg": int(m.sum()) - n_pos,
                       "overall_auc": pr.train_auc if split == "train" else pr.val_auc}
                if not valid(y):
                    rows.append({**row, "status": "skipped (<%d pos or neg)" % A["min_positives"]})
                    continue
                auc = auc_matrix(rankdata(x)[:, None], y[:, None])[0, 0]
                lo, hi = boot_ci(x, y, rng, A["within_dx_n_boot"])
                null = perm_null(x, y, rng, A["within_dx_n_perm"])
                rows.append({**row, "status": "ok", "auc": auc, "ci_lo": lo, "ci_hi": hi,
                             "fires_frac": float((x > 0).mean()),
                             "perm_null_p95": float(np.quantile(null, 0.95)),
                             "perm_p": float((1 + (null >= auc).sum()) / (1 + len(null)))})
    return pd.DataFrame(rows)


def stratified_control(set_name, labels, R_tr, R_va, dx_tr, dx_va, alive, rng):
    """Rerun the full search with labels permuted within each diagnosis (train and val independently)."""
    names = [k for k, (ytr, _) in labels.items() if valid(ytr)]
    Ytr = np.stack([labels[k][0] for k in names], 1)
    Yva = np.stack([labels[k][1] for k in names], 1)
    va_ok = np.array([valid(labels[k][1]) for k in names])

    def shuffle_within(dx):
        idx = np.arange(len(dx))
        for d in np.unique(dx):
            m = np.where(dx == d)[0]
            idx[m] = rng.permutation(m)
        return idx

    out = []
    for _ in range(A["within_dx_n_strat_shuffles"]):
        a_tr = auc_matrix(R_tr, Ytr[shuffle_within(dx_tr)])
        a_va = np.where(va_ok[:, None], auc_matrix(R_va, Yva[shuffle_within(dx_va)]), np.nan)
        _, t, v = best_match(a_tr, a_va, alive)
        out.append({"set": set_name, "max_train_auc": np.nanmax(t),
                    "n_train_ge": int(np.nansum(t >= A["holds_up_auc"])),
                    "max_val_auc": np.nanmax(v), "n_holds_up": int(np.nansum(v >= A["holds_up_auc"]))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True, help="existing folder under results/units/")
    a = ap.parse_args()
    run = C.RESULTS_DIR / "units" / a.run_name
    out = run / "within_dx"
    if out.exists():
        raise FileExistsError(f"{out} exists (outputs are never overwritten)")
    info = json.loads((run / "run_info.json").read_text())
    label = info["run"]
    bb = get(info.get("backbone", "classifier"))
    src = sae_source(info["sae_pool"], info["sae_d_hidden"], info["sae_l1"], bb)
    ck = torch.load(src, map_location="cpu", weights_only=False)
    rng = np.random.default_rng(C.SEED)

    f_tr, tr_df = load_split("train", bb)
    f_va, va_df = load_split("val", bb)
    act_tr, act_va = activations(ck, f_tr), activations(ck, f_va)
    dx_tr, dx_va = tr_df["label"].to_numpy(), va_df["label"].to_numpy()
    sets = label_sets(tr_df, va_df)
    thr = A["holds_up_auc"]

    units = pd.concat([pd.read_csv(run / f"units_{s}.csv") for s in ("full", "grouped")])
    pairs = units[units.val_auc >= thr][["unit", "set", "best_label", "train_auc", "val_auc", "best_dx_train",
                                          "dx_auc_train"]].rename(columns={"best_label": "label"})
    pairs = pairs.sort_values(["set", "val_auc"], ascending=[True, False]).reset_index(drop=True)

    splits = {"train": (act_tr, dx_tr, sets), "val": (act_va, dx_va, sets)}
    tab = within_dx_table(pairs, splits, rng)

    alive = (act_tr > 0).any(0)
    R_tr, R_va = rankdata(act_tr, axis=0), rankdata(act_va, axis=0)
    ctrl = pd.concat([stratified_control(s, sets[s], R_tr, R_va, dx_tr, dx_va, alive, rng) for s in sets])
    real = {s: int((units.query("set == @s").val_auc >= thr).sum()) for s in sets}
    ctrl_sum = pd.DataFrame([{
        "set": s, "real_n_holds_up": real[s],
        "dxshuf_n_holds_up_mean": c.n_holds_up.mean(), "dxshuf_n_holds_up_p95": c.n_holds_up.quantile(0.95),
        "dxshuf_n_holds_up_max": c.n_holds_up.max(),
        "frac_shuffles_ge_real": float((c.n_holds_up >= real[s]).mean()),
        "dxshuf_max_val_auc_mean": c.max_val_auc.mean(), "dxshuf_max_val_auc_p95": c.max_val_auc.quantile(0.95),
        "dxshuf_n_train_ge_mean": c.n_train_ge.mean(),
    } for s, c in ctrl.groupby("set", sort=False)])

    out.mkdir(parents=True)
    for df, name in [(pairs, "pairs.csv"), (tab, "within_dx.csv"), (ctrl, "dx_stratified_control.csv"),
                     (ctrl_sum, "dx_stratified_summary.csv")]:
        df.insert(0, "run", label)
        df.to_csv(out / name, index=False)
    (out / "run_info.json").write_text(json.dumps(
        {"run": label, "backbone": bb.name, "sae_source": str(src), "splits_read": ["train", "val"], "seed": C.SEED,
         "settings": {k: A[k] for k in ("min_positives", "holds_up_auc", "within_dx_n_boot",
                                          "within_dx_n_perm", "within_dx_n_strat_shuffles")}}, indent=2))
    (out / "README.txt").write_text(
        f"{label.upper()} - within-diagnosis check\n\n"
        "within_dx.csv: AUC of each unit that holds up vs its label, inside one diagnosis only, train and val.\n"
        "  ci_lo/ci_hi = 95% stratified bootstrap; perm_null_p95/perm_p = label shuffled inside the diagnosis.\n"
        "  Train AUCs are optimistic (label chosen on train); val AUCs are mildly optimistic (units were\n"
        "  selected by overall val AUC). p-values are not corrected for the number of cells.\n"
        "dx_stratified_*.csv: whole search rerun with labels shuffled within diagnosis.\n"
        "Test set not read.\n")

    # ------------------------------------------------ print
    print(f"\n##### {label.upper()} - within-diagnosis check  ->  {out}")
    print(f"SAE {src.name} | pairs that hold up: {len(pairs)} ({pairs.unit.nunique()} units)")
    ok = tab[tab.status == "ok"]
    show = ok[["unit", "set", "label", "split", "diagnosis", "n_pos", "n_neg", "overall_auc", "auc", "ci_lo",
               "ci_hi", "perm_null_p95", "perm_p"]]
    print("\nscored cells (diagnosis with >= %d pos and neg for the label in that split):" % A["min_positives"])
    print(fmt(show))
    sk = tab[tab.status != "ok"].groupby(["split", "diagnosis"]).size().unstack(fill_value=0)
    print(f"\nskipped cells (split x diagnosis): {len(tab) - len(ok)} of {len(tab)}")
    print(fmt(sk.reset_index()))
    print("\n##### whole search with labels shuffled WITHIN diagnosis (%d shuffles)" % A["within_dx_n_strat_shuffles"])
    print(fmt(ctrl_sum.drop(columns="run")))


if __name__ == "__main__":
    main()
