"""
evaluate.py — Evaluation: accuracy, confusion matrix, per-class precision/recall/F1.

Usage:
    python evaluate.py --checkpoint checkpoints/best_model.pt
    python evaluate.py --checkpoint checkpoints/best_model.pt --split test
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_fscore_support
)

from config import (
    PROCESSED_DIR, CHECKPOINT_DIR, LOG_DIR,
    CLASSES, NUM_CLASSES, RANDOM_SEED
)
from model import load_checkpoint
from dataset import load_splits
from utils import get_device, seed_everything, Normalizer


def collect_predictions(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_true = [], []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            logits = model(X)
            preds  = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(y.numpy())

    return np.array(all_preds), np.array(all_true)


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], save_path: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#13131f")

    # Normalize to % per true class
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)

    # Labels
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right", color="white")
    ax.set_yticklabels(classes, color="white")
    ax.set_xlabel("Predicted", color="white", fontsize=12)
    ax.set_ylabel("True", color="white", fontsize=12)
    ax.set_title("Confusion Matrix (row-normalized)", color="white", fontsize=13)
    ax.tick_params(colors="white")

    # Cell annotations
    for i in range(len(classes)):
        for j in range(len(classes)):
            pct  = cm_norm[i, j]
            raw  = cm[i, j]
            color = "white" if pct > 0.5 else "#ccc"
            ax.text(j, i, f"{pct:.0%}\n({raw})",
                    ha="center", va="center", fontsize=9, color=color)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[evaluate] Confusion matrix → {save_path}")


def plot_per_class_bars(precision, recall, f1, classes, save_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.patch.set_facecolor("#1e1e2e")

    metrics   = [precision, recall, f1]
    titles    = ["Precision", "Recall", "F1-Score"]
    colors    = ["#3498db", "#2ecc71", "#e67e22"]

    for ax, vals, title, color in zip(axes, metrics, titles, colors):
        ax.set_facecolor("#13131f")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#444")
        bars = ax.bar(classes, vals, color=color, alpha=0.85, edgecolor="#555")
        ax.set_ylim(0, 1.05)
        ax.set_title(title, color="white", fontsize=11)
        ax.set_xticklabels(classes, color="white", rotation=20)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{v:.2f}", ha="center", va="bottom", color="white", fontsize=9)

    plt.suptitle("Per-Class Metrics", color="white", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[evaluate] Per-class metrics → {save_path}")


def evaluate(checkpoint_path: Path, split: str = "test", processed_dir: Path = PROCESSED_DIR):
    seed_everything(RANDOM_SEED)
    device = get_device()

    # Load model
    model, ckpt = load_checkpoint(checkpoint_path, device)
    print(f"[evaluate] Loaded checkpoint: epoch={ckpt['epoch']}  val_acc={ckpt['val_acc']:.1%}")

    # Load data splits
    normalizer = Normalizer.load(processed_dir / "normalizer.npz")
    splits     = load_splits(processed_dir, normalizer)

    loader_key = f"{split}_loader"
    if loader_key not in splits:
        raise ValueError(f"Unknown split '{split}'. Choose from: train, val, test")
    loader = splits[loader_key]

    # Collect predictions
    preds, true = collect_predictions(model, loader, device)

    # Overall accuracy
    accuracy = (preds == true).mean()
    print(f"\n{'═'*50}")
    print(f"  Split     : {split}")
    print(f"  Samples   : {len(true)}")
    print(f"  Accuracy  : {accuracy:.1%}")
    print(f"{'═'*50}\n")

    # Classification report
    print(classification_report(true, preds, target_names=CLASSES, digits=3))

    # Per-class precision / recall / F1
    precision, recall, f1, support = precision_recall_fscore_support(
        true, preds, labels=list(range(NUM_CLASSES)), zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(true, preds, labels=list(range(NUM_CLASSES)))

    # Save plots
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, CLASSES, LOG_DIR / f"confusion_matrix_{split}.png")
    plot_per_class_bars(precision, recall, f1, CLASSES, LOG_DIR / f"per_class_metrics_{split}.png")

    print(f"\n[evaluate] All plots saved to {LOG_DIR}/")
    return accuracy, precision, recall, f1


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained MotionGRU model")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best_model.pt")
    parser.add_argument("--split",      type=str,  default="test",
                        choices=["train", "val", "test"],
                        help="Which data split to evaluate on (default: test)")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        print(f"[ERROR] Checkpoint not found: {args.checkpoint}")
        print("  Run train.py first.")
        return

    evaluate(args.checkpoint, args.split, args.processed_dir)


if __name__ == "__main__":
    main()
