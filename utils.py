"""
utils.py — Shared utilities: normalization, logging, reproducibility.
"""

import random
import numpy as np
import pandas as pd
import torch
import json
from pathlib import Path
from config import FEATURE_COLS, CLASSES, CLASS_TO_IDX, RANDOM_SEED


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────

def seed_everything(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────
# CSV helpers
# ─────────────────────────────────────────────

def load_raw_csv(path: str | Path) -> pd.DataFrame:
    """Load a raw data CSV, parse timestamp, return sorted DataFrame."""
    df = pd.read_csv(path)
    required = {"timestamp", *FEATURE_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV {path} is missing columns: {missing}")
    df["timestamp"] = pd.to_numeric(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def load_labeled_csv(path: str | Path) -> pd.DataFrame:
    """Load a labeled CSV (must have 'label' column)."""
    df = load_raw_csv(path)
    if "label" not in df.columns:
        raise ValueError(f"CSV {path} has no 'label' column. Run autolabel.py or label_tool.py first.")
    unknown = set(df["label"].dropna().unique()) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unknown labels in {path}: {unknown}. Expected: {CLASSES}")
    df = df.dropna(subset=["label"])
    df["label_idx"] = df["label"].map(CLASS_TO_IDX)
    return df


# ─────────────────────────────────────────────
# Normalization (fit on train, apply everywhere)
# ─────────────────────────────────────────────

class Normalizer:
    """Z-score normalizer per feature. Fit on training data only."""

    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.std_:  np.ndarray | None = None

    def fit(self, X: np.ndarray):
        """X: (N, T, F) or (N, F)"""
        flat = X.reshape(-1, X.shape[-1])
        self.mean_ = flat.mean(axis=0)
        self.std_  = flat.std(axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None, "Call fit() first"
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str | Path):
        np.savez(path, mean=self.mean_, std=self.std_)

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        n = cls()
        d = np.load(path)
        n.mean_ = d["mean"]
        n.std_  = d["std"]
        return n


# ─────────────────────────────────────────────
# Device selection
# ─────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─────────────────────────────────────────────
# Pretty print class distribution
# ─────────────────────────────────────────────

def print_class_distribution(labels: np.ndarray | list, title: str = "Distribution"):
    counts = {c: 0 for c in CLASSES}
    for lbl in labels:
        if isinstance(lbl, (int, np.integer)):
            from config import IDX_TO_CLASS
            lbl = IDX_TO_CLASS[int(lbl)]
        counts[lbl] = counts.get(lbl, 0) + 1
    total = sum(counts.values())
    print(f"\n{'─'*40}")
    print(f"  {title}")
    print(f"{'─'*40}")
    for c, n in counts.items():
        bar = "█" * int(30 * n / max(total, 1))
        print(f"  {c:<8} {n:>5}  {bar}")
    print(f"  {'TOTAL':<8} {total:>5}")
    print(f"{'─'*40}\n")
