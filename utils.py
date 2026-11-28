"""Small shared helpers: seeding, metrics, table printing."""
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score

import config as C


def set_seed(seed: int = C.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def classification_metrics(y_true, y_pred) -> dict:
    labels = list(range(len(C.CLASSES)))
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
        "acc": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        **{f"recall_{c}": r for c, r in zip(C.CLASSES, rec)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels),
    }


def per_class_table(metrics: dict, y_true) -> pd.DataFrame:
    n = np.bincount(np.asarray(y_true), minlength=len(C.CLASSES))
    return pd.DataFrame({
        "class": C.CLASSES,
        "n": n,
        "recall": [metrics[f"recall_{c}"] for c in C.CLASSES],
    })


def confusion_table(cm) -> pd.DataFrame:
    return pd.DataFrame(cm, index=[f"true {c}" for c in C.CLASSES],
                        columns=[f"pred {c}" for c in C.CLASSES])


def fmt(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda v: f"{v:.3f}")
