"""BrEaST / BUS-BRA image loading and transforms (rules in config.BREAST).

Image -> alpha composited onto black -> one grey channel -> padded to a centred square with black ->
(train) RandomResizedCrop/flip/rotation/brightness-contrast, (eval) resize to 224 -> 3 identical channels ->
ImageNet mean/std. The tumour/other masks are never read.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

import config as C

B = C.BREAST
CACHE_SIDE = 448        # padded squares are cached at this side (>= 2x the 224 input) to keep loading cheap


def load_square(path, side=CACHE_SIDE) -> Image.Image:
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, im)
    g = im.convert("L")
    w, h = g.size
    s = max(w, h)
    sq = Image.new("L", (s, s), 0)
    sq.paste(g, ((s - w) // 2, (s - h) // 2))
    return sq.resize((side, side), Image.BILINEAR)


class _Rep3:
    def __call__(self, t):
        return t.expand(3, -1, -1).contiguous()


def build_transform(train: bool):
    norm = T.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD)
    size = B["img_size"]
    if not train:
        return T.Compose([T.Resize((size, size)), T.ToTensor(), _Rep3(), norm])
    a = B["aug"]
    return T.Compose([
        T.RandomResizedCrop(size, scale=a["rrc_scale"], ratio=a["rrc_ratio"]),
        T.RandomHorizontalFlip(a["hflip_p"]),
        T.RandomVerticalFlip(a["vflip_p"]),
        T.RandomRotation(a["rotation_deg"]),
        T.ColorJitter(brightness=a["color_jitter"][0], contrast=a["color_jitter"][1]),
        T.ToTensor(), _Rep3(), norm,
    ])


class BreastDataset(Dataset):
    """Returns (image, label, case_id). Images are cached once per process (252 x 448^2 bytes = 50 MB)."""
    _cache = {}

    def __init__(self, df, transform):
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].to_numpy()
        self.ids = df["case_id"].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def _img(self, p):
        if p not in self._cache:
            self._cache[p] = load_square(p)
        return self._cache[p]

    def __getitem__(self, i):
        return self.transform(self._img(self.paths[i])), int(self.labels[i]), int(self.ids[i])


class AugViews(Dataset):
    def __init__(self, base, k):
        self.base, self.k, self.n = base, k, len(base)

    def __len__(self):
        return self.n * self.k

    def __getitem__(self, i):
        return self.base[i % self.n]


def busbra_images(root=None):
    """BUS-BRA ultrasound images only (masks and csv files skipped), sorted."""
    root = Path(root or B["busbra_root"])
    ps = sorted(p for p in root.rglob("*.png") if "mask" not in str(p).lower())
    if not ps:
        raise FileNotFoundError(f"no BUS-BRA images under {root}")
    return ps


class UnlabelledImages(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = list(paths), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_square(self.paths[i])), -1, i
