"""Study 1/2: 512-d features (after global average pool, before fc / concept heads) from a frozen backbone.

    python extract_features.py                         # Study 1 classifier: train/val/test, clean
    python extract_features.py --what aug              # SAE.aug_views augmented views of TRAIN images
    python extract_features.py --what extra            # SAE.extra_image_dir (e.g. HAM10000), clean, no labels
    python extract_features.py --what all
    python extract_features.py --backbone cbm/joint_lam0.1_seed0 --what all   # CBM: train/val only

Writes <feat_dir>/{train,val[,test]}.npz, train_aug.npz, extra.npz; feat_dir is features/ for the
classifier and features/cbm/<run>/ for a CBM (see backbones.py).
Derm7pt files hold feats, case_num, label, diagnosis and the 7 checklist columns (CBM: + concept_probs).
test.npz is written for the Study 1 classifier only, for the final evaluation; the SAE and unit analysis never read it.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import config as C
from backbones import CLASSIFIER, Backbone, get
from data import (AugViews, DermDataset, ImageFolderUnlabelled, build_transform, list_images,
                  load_meta, make_loader)
from utils import classification_metrics, set_seed


@torch.no_grad()
def extract(model, loader, device, with_probs=False):
    feats, ids, probs = [], [], []
    for x, _, i in loader:
        f = model.features(x.to(device, non_blocking=True)).float()   # fp32, no autocast
        feats.append(f.cpu())
        ids.append(i)
        if with_probs:
            probs.append(model.probs(model.concept_logits(f)).cpu())
    out = torch.cat(feats).numpy(), torch.cat(ids).numpy()
    return out + (torch.cat(probs).numpy(),) if with_probs else out


def _model(device, bb: Backbone):
    model = bb.load(device)
    info = bb.checkpoint_info()
    print(f"backbone: {bb.name} ({bb.ckpt.name}, seed {info['seed']}, epoch {info['epoch']})")
    return model, bb.stamp, info["seed"]


def extract_splits(device, bb: Backbone = CLASSIFIER, splits=None):
    splits = splits or (("train", "val") if (bb.is_cbm or bb.is_clf_seed) else ("train", "val", "test"))
    model, name, seed = _model(device, bb)
    tf = build_transform(train=False)
    df = load_meta()
    bb.feat_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        part = df[df.split == split].reset_index(drop=True)
        loader = make_loader(DermDataset(part, tf), C.FEAT["batch_size"], C.FEAT["num_workers"])
        out = extract(model, loader, device, with_probs=bb.is_cbm)
        feats, case_num = out[0], out[1]
        assert (case_num == part["case_num"].to_numpy()).all(), "loader order changed"
        extra = {"concept_probs": out[2]} if bb.is_cbm else {}
        np.savez(bb.feat_dir / f"{split}.npz", feats=feats, case_num=case_num,
                 label=part["label"].to_numpy(), diagnosis=part["diagnosis"].to_numpy(),
                 **{c: part[c].to_numpy() for c in C.CHECKLIST}, **extra,
                 classifier=name, classifier_seed=seed)
        print(f"{split}: {feats.shape} -> {bb.feat_dir}")
        if split == "val":
            # Consistency check: the head on saved features must reproduce the model's val
            # predictions. Uses val labels only to print, not to choose anything.
            with torch.no_grad():
                pred = bb.head(model, torch.from_numpy(feats).to(device)).argmax(1).cpu().numpy()
            print(f"  check: head(features) val bal_acc = "
                  f"{classification_metrics(part['label'].to_numpy(), pred)['bal_acc']:.3f}")


def aug_stamp(bb: Backbone = CLASSIFIER):
    return {"classifier": bb.stamp, "k": C.SAE["aug_views"], "aug": C.SAE["aug_name"], "seed": C.SEED}


def extract_train_aug(device, bb: Backbone = CLASSIFIER):
    """K augmented views of every Derm7pt TRAIN image (no labels used)."""
    set_seed(C.SEED)
    model, name, _ = _model(device, bb)
    k = C.SAE["aug_views"]
    part = load_meta().query("split == 'train'").reset_index(drop=True)
    ds = AugViews(DermDataset(part, build_transform(train=True, aug=C.SAE["aug_name"])), k)
    feats, case_num = extract(model, make_loader(ds, C.FEAT["batch_size"], C.FEAT["num_workers"]), device)
    bb.feat_dir.mkdir(parents=True, exist_ok=True)
    np.savez(bb.feat_dir / "train_aug.npz", feats=feats, case_num=case_num, **aug_stamp(bb))
    print(f"train_aug: {feats.shape} ({k} views x {len(part)} train images, aug '{C.SAE['aug_name']}')")


def extra_files(root):
    return list_images(root, C.SAE["extra_exts"], C.SAE["extra_exclude"])


def extra_stamp(root, bb: Backbone = CLASSIFIER):
    files = extra_files(root)
    return {"classifier": bb.stamp, "root": str(Path(root).resolve()), "n_files": len(files)}


def extract_extra(device, root, bb: Backbone = CLASSIFIER):
    """Unlabelled extra images with the same eval preprocessing as Derm7pt."""
    model, name, _ = _model(device, bb)
    ds = ImageFolderUnlabelled(root, build_transform(train=False), C.SAE["extra_exts"], C.SAE["extra_exclude"])
    feats, _ = extract(model, make_loader(ds, C.FEAT["batch_size"], C.FEAT["num_workers"]), device)
    bb.feat_dir.mkdir(parents=True, exist_ok=True)
    np.savez(bb.feat_dir / "extra.npz", feats=feats, paths=np.array([str(p) for p in ds.paths]), **extra_stamp(root, bb))
    print(f"extra: {feats.shape} from {root}")


def is_fresh(path, stamp: dict) -> bool:
    """True if a cached npz exists and was made with the same settings."""
    if not Path(path).exists():
        return False
    d = np.load(path, allow_pickle=True)
    return all(k in d and str(d[k]) == str(v) for k, v in stamp.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["splits", "aug", "extra", "all"], default="splits")
    ap.add_argument("--extra-dir", help="overrides SAE.extra_image_dir")
    ap.add_argument("--backbone", default="classifier", help='"classifier" or "cbm/<run>"')
    a = ap.parse_args()
    set_seed(C.SEED)
    bb = get(a.backbone)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C.FEAT_DIR.mkdir(exist_ok=True)
    if a.what in ("splits", "all"):
        extract_splits(device, bb)
    if a.what in ("aug", "all") and C.SAE["aug_views"] > 0:
        extract_train_aug(device, bb)
    extra = a.extra_dir or C.SAE["extra_image_dir"]
    if a.what in ("extra", "all"):
        if not extra:
            print("no extra_image_dir set; skipping extra")
        else:
            extract_extra(device, extra, bb)


if __name__ == "__main__":
    main()
