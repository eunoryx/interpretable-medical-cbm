"""LIDC analysis tables and datasets (train/val only unless final=True).

Analysis set = included (>= 3 readers, >= 3 mm), cropped, labelled (mean malignancy != 3) nodules, with the
grouped concept values (results/lidc/data/grouping.json) of the concepts that survived the grouping rule.
"""
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

import config as C

L = C.LIDC
DATA = L["results"] / "data"
CLASSES = ["benign", "malignant"]


def grouping():
    g = json.load(open(DATA / "grouping.json"))
    maps = {k: {int(a): int(b) for a, b in v.items()} for k, v in g["maps"].items()}
    kept = [k for k in L["concepts_final"] if len(set(maps[k].values())) > 1]
    vocab = {k: sorted(set(maps[k].values())) for k in kept}
    return maps, kept, vocab


def _joined():
    nod = pd.read_csv(DATA / "nodules.csv")
    meta = pd.read_csv(DATA / "crops_meta.csv").drop_duplicates(["patient_id", "series_uid", "nodule"], keep="last")
    m = nod.merge(meta.drop(columns=["split", "included", "centroid_z_mm"]), on=["patient_id", "series_uid", "nodule"])
    excl = set(L["exclude_patients"]) | set(L["exclude_patients_more"])
    return m[~m.patient_id.isin(excl)].copy()


def analysis(final=False):
    m = _joined()
    maps, kept, vocab = grouping()
    lab = m[m.included & m.malignancy.notna()].copy()
    if not final:
        lab = lab[lab.split.isin(["train", "val"])]
    lab["label"] = lab.malignancy.astype(int)
    for k in kept:
        lab[k + "_g"] = lab[k].map(maps[k])
        lab[k + "_idx"] = lab[k + "_g"].map({v: i for i, v in enumerate(vocab[k])})
    lab["case_id"] = np.arange(len(lab))
    lab["path"] = lab.file.map(lambda f: str(L["crops"] / f))
    return lab.reset_index(drop=True), kept, vocab


def extra_pool_train():
    """Crops of non-analysed clusters (mean 3, < 3 readers, < 3 mm) of TRAIN-split patients only."""
    m = _joined()
    ana = m.included & m.malignancy.notna()
    x = m[~ana & (m.split == "train")].copy()
    assert set(x.split) <= {"train"}
    x["path"] = x.file.map(lambda f: str(L["crops"] / f))
    return x.reset_index(drop=True)


class Norm:
    def __init__(self):
        self.m = torch.tensor(C.IMAGENET_MEAN).view(3, 1, 1); self.s = torch.tensor(C.IMAGENET_STD).view(3, 1, 1)

    def __call__(self, x):
        return (x - self.m) / self.s


class Clamp01:
    def __call__(self, t):
        return t.clamp(0, 1)


def build_transform(train):
    if not train:
        return Norm()
    a = L["aug"]
    return T.Compose([T.RandomHorizontalFlip(a["hflip_p"]), T.RandomVerticalFlip(a["vflip_p"]),
                      T.RandomRotation(a["rotation_deg"]),
                      T.RandomResizedCrop(L["img_size"], scale=a["rrc_scale"], ratio=a["rrc_ratio"], antialias=True),
                      T.ColorJitter(brightness=a["brightness"], contrast=a["contrast"]),
                      Clamp01(), Norm()])


class CropDS(Dataset):
    """Returns (image, label, case_id); label -1 for unlabelled pools."""

    def __init__(self, df, transform, labelled=True):
        self.paths = df.path.tolist()
        self.labels = df.label.to_numpy() if labelled else np.full(len(df), -1)
        self.ids = df.case_id.to_numpy() if "case_id" in df else np.arange(len(df))
        self.t = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(self.paths[i]).astype(np.float32))
        return self.t(x), int(self.labels[i]), int(self.ids[i])


class AugViews(Dataset):
    def __init__(self, base, k):
        self.base, self.k, self.n = base, k, len(base)

    def __len__(self):
        return self.n * self.k

    def __getitem__(self, i):
        return self.base[i % self.n]
