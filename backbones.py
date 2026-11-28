"""Which frozen network the SAE pipeline reads features from.

    "classifier"            Study 1 ResNet-18 (checkpoints/classifier_best.pt); the original paths.
    "cbm/<run>"             Study 2 CBM backbone, e.g. "cbm/joint_lam0.1_seed0" (checkpoints/cbm/<run>.pt).

Each backbone has its own feature folder and SAE folders, so runs on different backbones never
overwrite each other. `stamp` is written into every feature file and SAE checkpoint and checked on load.
"""
from dataclasses import dataclass
from pathlib import Path

import config as C


@dataclass(frozen=True)
class Backbone:
    name: str

    @property
    def is_cbm(self):
        return self.name.startswith("cbm/")

    @property
    def is_clf_seed(self):
        """Chain job 2 (2026-11-28): "clf/seed<N>" = Study 1 classifier, chosen setting, seed N (train/val only)."""
        return self.name.startswith("clf/")

    @property
    def run(self):
        return self.name.split("/", 1)[1] if (self.is_cbm or self.is_clf_seed) else None

    @property
    def ckpt(self) -> Path:
        if self.is_clf_seed:
            return C.CKPT_DIR / f"classifier_lr0.0001_ep12_strong_{self.run}.pt"
        return C.CKPT_DIR / ("cbm" / Path(f"{self.run}.pt") if self.is_cbm else Path(C.CLF["ckpt_name"]))

    @property
    def stamp(self) -> str:
        if self.is_clf_seed:
            return self.ckpt.name
        return f"cbm/{self.run}.pt" if self.is_cbm else C.CLF["ckpt_name"]

    @property
    def feat_dir(self) -> Path:
        if self.is_clf_seed:
            return C.FEAT_DIR / "clf" / self.run
        return C.FEAT_DIR / "cbm" / self.run if self.is_cbm else C.FEAT_DIR

    def sae_results(self, pool) -> Path:
        if self.is_clf_seed:
            return C.RESULTS_DIR / "sae" / "clf" / self.run / pool
        return C.RESULTS_DIR / "sae" / ("cbm" / Path(self.run) / pool if self.is_cbm else Path(pool))

    def sae_ckpts(self, pool) -> Path:
        if self.is_clf_seed:
            return C.CKPT_DIR / "sae" / "clf" / self.run / pool
        return C.CKPT_DIR / "sae" / ("cbm" / Path(self.run) / pool if self.is_cbm else Path(pool))

    @property
    def sae_best(self) -> Path:
        """Alias of the chosen SAE. Study 1 keeps checkpoints/sae_best.pt."""
        if self.is_clf_seed:
            return C.CKPT_DIR / "sae" / "clf" / self.run / "sae_best.pt"
        return C.CKPT_DIR / "sae" / "cbm" / self.run / "sae_best.pt" if self.is_cbm else C.CKPT_DIR / "sae_best.pt"

    def load(self, device="cpu"):
        from models import load_cbm, load_classifier
        return (load_cbm if self.is_cbm else load_classifier)(self.ckpt, device)

    def checkpoint_info(self):
        import torch
        ck = torch.load(self.ckpt, map_location="cpu", weights_only=False)
        return {"seed": ck["seed"], "epoch": ck["epoch"]}

    @staticmethod
    def head(model, f):
        """Diagnosis logits from 512-d features (fc for the classifier, concepts -> dx for a CBM)."""
        if hasattr(model, "heads"):
            return model.dx(model.probs(model.concept_logits(f)))
        return model.fc(f)


CLASSIFIER = Backbone("classifier")


def get(name: str | None) -> Backbone:
    b = Backbone(name or "classifier")
    if not b.ckpt.exists():
        raise FileNotFoundError(b.ckpt)
    return b
