"""
dataset.py — Converts labeled CSVs into windowed training samples.

Sliding window:
  INPUT : (WINDOW_SIZE, 4) array of [offsetX, offsetY, distance, velocity]
  OUTPUT: integer class index (0–3)

Also defines the PyTorch Dataset class used by train.py.

Usage:
    python dataset.py --input-dir data/labeled --output-dir data/processed
"""

import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from pathlib import Path
from tqdm import tqdm

from config import (
    FEATURE_COLS, LABEL_COL, WINDOW_SIZE, WINDOW_STEP,
    NUM_CLASSES, CLASSES, CLASS_TO_IDX,
    TRAIN_SPLIT, VAL_SPLIT, BATCH_SIZE, RANDOM_SEED
)
from utils import load_labeled_csv, Normalizer, seed_everything, print_class_distribution


# ─────────────────────────────────────────────
# Window extraction
# ─────────────────────────────────────────────

def extract_windows(df: pd.DataFrame, window_size: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract sliding windows from a labeled DataFrame.

    Returns:
        X: (N, window_size, n_features) float32
        y: (N,) int64
    """
    features = df[FEATURE_COLS].values.astype(np.float32)
    labels   = df["label_idx"].values.astype(np.int64)

    X_list, y_list = [], []
    n = len(features)

    for start in range(0, n - window_size + 1, step):
        end = start + window_size
        window_feat = features[start:end]
        # Use the most common label in this window as the ground truth
        window_lbls = labels[start:end]
        label = int(np.bincount(window_lbls, minlength=NUM_CLASSES).argmax())
        X_list.append(window_feat)
        y_list.append(label)

    if not X_list:
        return np.empty((0, window_size, len(FEATURE_COLS)), dtype=np.float32), \
               np.empty((0,), dtype=np.int64)

    return np.stack(X_list), np.array(y_list, dtype=np.int64)


def build_processed_dataset(input_dir: Path, output_dir: Path, window_size: int, step: int):
    """
    Load all labeled CSVs, extract windows, save as .npz files.
    Also fits a normalizer on the full dataset and saves it.
    """
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csvs = sorted(input_dir.glob("*.csv"))
    if not csvs:
        print(f"[ERROR] No labeled CSVs found in {input_dir}")
        return

    all_X, all_y = [], []

    for csv_path in csvs:
        print(f"  Processing {csv_path.name} ...", end=" ")
        try:
            df = load_labeled_csv(csv_path)
        except ValueError as e:
            print(f"\n  [SKIP] {e}")
            continue

        X, y = extract_windows(df, window_size, step)
        if len(X) == 0:
            print(f"[SKIP] Too short.")
            continue

        all_X.append(X)
        all_y.append(y)
        print(f"{len(X)} windows")

    if not all_X:
        print("[ERROR] No windows extracted. Check your labeled CSVs.")
        return

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)

    print_class_distribution(y, title="Full Dataset Distribution")

    # Fit normalizer on full set (train.py will refit on train split only —
    # this is a global normalizer for inspection; train.py overrides it)
    normalizer = Normalizer()
    normalizer.fit(X)
    normalizer.save(output_dir / "normalizer.npz")

    # Save raw (unnormalized) windows — train.py normalizes after splitting
    np.savez_compressed(
        output_dir / "dataset.npz",
        X=X, y=y
    )

    print(f"\n[dataset] Saved {len(X)} windows → {output_dir / 'dataset.npz'}")
    print(f"[dataset] Normalizer → {output_dir / 'normalizer.npz'}")
    print(f"[dataset] X shape: {X.shape}  y shape: {y.shape}")


# ─────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────

class MotionDataset(Dataset):
    """
    PyTorch Dataset for windowed motion sequences.
    X: (window_size, n_features) float32 tensor
    y: () int64 scalar tensor
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        assert len(X) == len(y), "X and y must have the same length"
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────
# Dataset splitting + DataLoader factory
# ─────────────────────────────────────────────

def load_splits(processed_dir: Path, normalizer: Normalizer) -> dict:
    """
    Load dataset.npz, normalize, split into train/val/test.
    Returns dict with keys: train_loader, val_loader, test_loader,
    train_ds, val_ds, test_ds.
    """
    seed_everything()
    data = np.load(processed_dir / "dataset.npz")
    X_raw = data["X"]
    y     = data["y"]

    n = len(X_raw)
    n_train = int(n * TRAIN_SPLIT)
    n_val   = int(n * VAL_SPLIT)
    n_test  = n - n_train - n_val

    # Shuffle with fixed seed before splitting
    rng = np.random.default_rng(RANDOM_SEED)
    perm = rng.permutation(n)
    X_raw = X_raw[perm]
    y     = y[perm]

    # Fit normalizer on TRAIN data only
    X_train_raw = X_raw[:n_train]
    normalizer.fit(X_train_raw)
    normalizer.save(processed_dir / "normalizer.npz")

    X_norm = normalizer.transform(X_raw)

    X_tr, y_tr = X_norm[:n_train],          y[:n_train]
    X_va, y_va = X_norm[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_te, y_te = X_norm[n_train+n_val:],    y[n_train+n_val:]

    train_ds = MotionDataset(X_tr, y_tr)
    val_ds   = MotionDataset(X_va, y_va)
    test_ds  = MotionDataset(X_te, y_te)

    # Weighted sampler to handle class imbalance in training
    class_counts = np.bincount(y_tr, minlength=NUM_CLASSES).astype(float)
    class_counts = np.where(class_counts == 0, 1, class_counts)
    weights = 1.0 / class_counts[y_tr]
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights).float(),
        num_samples=len(train_ds),
        replacement=True
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\n[dataset] Splits: train={n_train}  val={n_val}  test={n_test}")
    print_class_distribution(y_tr, title="Train Distribution")
    print_class_distribution(y_va, title="Val Distribution")

    return {
        "train_loader": train_loader,
        "val_loader":   val_loader,
        "test_loader":  test_loader,
        "train_ds":     train_ds,
        "val_ds":       val_ds,
        "test_ds":      test_ds,
        "n_train": n_train, "n_val": n_val, "n_test": n_test,
    }


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build windowed dataset from labeled CSVs")
    parser.add_argument("--input-dir",  type=Path, default=Path("data/labeled"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--window",     type=int,  default=WINDOW_SIZE,
                        help=f"Sliding window size (default: {WINDOW_SIZE})")
    parser.add_argument("--step",       type=int,  default=WINDOW_STEP,
                        help=f"Window step/stride (default: {WINDOW_STEP})")
    args = parser.parse_args()

    build_processed_dataset(args.input_dir, args.output_dir, args.window, args.step)


if __name__ == "__main__":
    main()
