"""Export the validation nodules for the interactive demo (demo_site/). VAL split only; nothing is trained.

    set -a; source configs/paths.env; set +a
    python export_demo.py            # writes demo_export/demo.json and demo_export/nodule_<i>.png, one per val nodule

Model: the saved joint CBM at the val-chosen lambda, seed 0. Concept probabilities and the diagnosis are
computed exactly as in lidc/intervention.py (saved val features -> concept heads -> softmax -> dx layer).
All val nodules are exported (136). The test split is never read.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score

import config as C
from lidc.table import analysis
from lidc.train import name_of

L = C.LIDC
SEED = 0
OUT = Path(__file__).resolve().parent / "demo_export"

# Readable class names for the grouped LIDC ratings (grouping from lidc.table.grouping()).
CLASS_NAMES = {
    "subtlety": ["1 to 3 (subtle)", "4", "5 (obvious)"],
    "calcification": ["absent", "present"],
    "sphericity": ["2 to 3 (ovoid)", "4", "5 (round)"],
    "margin": ["1 to 3 (poorly defined)", "4", "5 (sharp)"],
    "lobulation": ["1 (none)", "2", "3 to 5 (marked)"],
    "spiculation": ["1 (none)", "2", "3 to 5 (marked)"],
    "texture": ["1 to 4 (not fully solid)", "5 (solid)"],
}


def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def main():
    OUT.mkdir(exist_ok=True)
    lam = json.loads((L["results"] / "runs" / "chosen_lambda.json").read_text())["lam"]
    name = name_of("joint", lam, SEED)
    lab, kept, vocab = analysis()
    va = lab[lab.split == "val"].reset_index(drop=True)
    assert set(va.split) == {"val"}

    ck = torch.load(L["ckpts"] / f"{name}.pt", map_location="cpu", weights_only=False)
    assert ck["mode"] == "joint" and ck["concepts"] == kept
    sd = {k: v.numpy().astype(np.float64) for k, v in ck["state_dict"].items()}
    z = np.load(L["feats"] / name / "val.npz")
    assert (z["case_id"] == va.case_id.to_numpy()).all()
    f = z["feats"].astype(np.float64)
    P = [softmax(f @ sd[f"heads.{j}.weight"].T + sd[f"heads.{j}.bias"]) for j in range(len(kept))]
    T = [np.eye(len(vocab[k]))[va[k + "_idx"].to_numpy()] for k in kept]
    W, b = sd["dx.weight"], sd["dx.bias"]
    p_mal = lambda blocks: softmax(np.concatenate(blocks, 1) @ W.T + b)[:, 1]
    y = va.label.to_numpy()

    # sanity check against the saved results (whole val set, this seed)
    ba_model = balanced_accuracy_score(y, p_mal(P) >= 0.5)
    ba_oracle = balanced_accuracy_score(y, p_mal(T) >= 0.5)
    saved = json.loads((L["results"] / "runs" / name / "result.json").read_text())["dx_bal_acc"]
    assert abs(ba_model - saved) < 1e-9, (ba_model, saved)
    print(f"{name}: val bal. acc. {ba_model:.4f} (saved {saved:.4f}), all concepts replaced {ba_oracle:.4f}")

    for old in OUT.glob("nodule_*.png"):
        old.unlink()
    pm = p_mal(P)
    nodules = []
    for i in range(len(va)):
        row = va.iloc[i]
        img = np.load(row.path).astype(np.float32)[1]          # centre slice, lung window already applied
        Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).save(OUT / f"nodule_{i}.png")
        nodules.append({
            "image": f"nodule_{i}.png",
            "source": Path(row.file).name,
            "diameter_mm": round(float(row.diameter_mm), 1),
            "true_label": int(y[i]),
            "p_malignant": float(pm[i]),
            "concepts": [{"name": k, "pred_probs": [round(float(v), 5) for v in P[j][i]],
                          "true_class": int(row[k + "_idx"])} for j, k in enumerate(kept)],
        })

    json.dump({
        "model": f"{name} (joint CBM, lambda {lam}, seed {SEED})",
        "split": "val",
        "concepts": [{"name": k, "classes": CLASS_NAMES[k]} for k in kept],
        "dx_weight": W.tolist(), "dx_bias": b.tolist(),
        "val_bal_acc_this_seed": ba_model, "val_bal_acc_all_true_concepts_this_seed": ba_oracle,
        "nodules": nodules,
    }, open(OUT / "demo.json", "w"), indent=1)
    print("wrote", len(nodules), "nodules to", OUT)


if __name__ == "__main__":
    main()
