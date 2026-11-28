"""Derm7pt loading: metadata, official splits, transforms, datasets.

Only the dermoscopic image (`derm` column) is used.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

import config as C

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------- metadata
def load_meta() -> pd.DataFrame:
    """meta.csv plus `label` (0..4), `label_name`, `image_path` and `split`."""
    df = pd.read_csv(C.META_CSV)
    unknown = set(df["diagnosis"]) - set(C.DIAGNOSIS_TO_CLASS)
    if unknown:
        raise ValueError(f"Diagnoses missing from DIAGNOSIS_TO_CLASS: {unknown}")
    df["label_name"] = df["diagnosis"].map(C.DIAGNOSIS_TO_CLASS)
    df["label"] = df["label_name"].map({c: i for i, c in enumerate(C.CLASSES)})
    df["image_path"] = df["derm"].map(lambda p: str(C.IMAGE_DIR / p))

    df["split"] = None
    for name, path in C.SPLIT_FILES.items():
        idx = pd.read_csv(path)["indexes"].to_numpy()
        if df.loc[idx, "split"].notna().any():
            raise ValueError(f"Split overlap involving {name}")
        df.loc[idx, "split"] = name
    if df["split"].isna().any():
        raise ValueError("Some cases are not in any split")
    return df


def load_split(name: str, df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load_meta() if df is None else df
    return df[df["split"] == name].reset_index(drop=True)


def checklist_targets(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Binary one-vs-rest targets for every checklist value, plus grouped
    absent-vs-present versions. Keys look like 'streaks=irregular' (full) and
    'streaks:present' (grouped)."""
    out = {}
    for col in C.CHECKLIST:
        for val in sorted(df[col].unique()):
            out[f"{col}={val}"] = (df[col] == val).to_numpy().astype(np.int8)
    for col in C.CHECKLIST_GROUPED:
        out[f"{col}:present"] = (df[col] != C.ABSENT_VALUE).to_numpy().astype(np.int8)
    return out


def class_counts(labels) -> np.ndarray:
    return np.bincount(np.asarray(labels), minlength=len(C.CLASSES))


# ---------------------------------------------------------------- transforms
def build_transform(train: bool, aug: str = "light", size: int = None, geometry: str = "squash",
                    mean_std=None):
    """geometry "squash" = default pipeline; "crop" = keep aspect (see config.CBM_IMPROVE).
    mean_std = (mean, std) for a non-ImageNet backbone (e.g. BiomedCLIP); default ImageNet."""
    size = size or C.IMG_SIZE
    norm = T.Normalize(*(mean_std or (C.IMAGENET_MEAN, C.IMAGENET_STD)))
    assert geometry in ("squash", "crop"), geometry
    if not train:
        if geometry == "crop":
            return T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), norm])
        return T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
    a = C.AUGS[aug]
    ratio = a["rrc_ratio"] if geometry == "squash" else tuple(r / C.IMG_ASPECT for r in a["rrc_ratio"])
    return T.Compose([
        T.RandomResizedCrop(size, scale=a["rrc_scale"], ratio=ratio),
        T.RandomHorizontalFlip(a["hflip_p"]),
        T.RandomVerticalFlip(a["vflip_p"]),
        T.RandomRotation(a["rotation_deg"]),
        T.ColorJitter(*a["color_jitter"]),
        T.ToTensor(),
        norm,
    ])


# ---------------------------------------------------------------- datasets
class DermDataset(Dataset):
    """Returns (image, label, case_num)."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].to_numpy()
        self.case_nums = df["case_num"].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), int(self.labels[i]), int(self.case_nums[i])


class AugViews(Dataset):
    """K random augmented views of each image in `base`. Item i is view i // N of
    image i % N. Returns (image, label, case_num) like the base dataset."""

    def __init__(self, base: Dataset, k: int):
        self.base, self.k, self.n = base, k, len(base)

    def __len__(self):
        return self.n * self.k

    def __getitem__(self, i):
        return self.base[i % self.n]


def list_images(root, exts=tuple(IMG_EXTS), exclude=()):
    """Recursive, sorted image list; skips paths containing any `exclude` string."""
    exts = {e.lower() for e in exts}
    return sorted(p for p in Path(root).rglob("*")
                  if p.is_file() and p.suffix.lower() in exts
                  and not any(x.lower() in str(p).lower() for x in exclude))


class ImageFolderUnlabelled(Dataset):
    """Any folder of images (recursive), e.g. HAM10000/ISIC, for SAE training.
    No labels or metadata are read. Returns (image, -1, index)."""

    def __init__(self, root, transform, exts=tuple(IMG_EXTS), exclude=()):
        self.paths = list_images(root, exts, exclude)
        if not self.paths:
            raise FileNotFoundError(f"No images found under {root}")
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), -1, i


# ---------------------------------------------------------------- loaders
def _seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    import random
    random.seed(s)


def make_loader(ds, batch_size, num_workers, shuffle=False, sampler=None, seed=C.SEED):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=_seed_worker,
        generator=g,
    )


def balanced_sampler(labels, seed=C.SEED) -> WeightedRandomSampler:
    counts = class_counts(labels)
    w = 1.0 / counts[np.asarray(labels)]
    g = torch.Generator()
    g.manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(labels),
                                 replacement=True, generator=g)
