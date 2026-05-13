"""
train.py — Train the MotionGRU model.

Features:
  - Weighted random sampling to handle class imbalance
  - Learning rate scheduler (ReduceLROnPlateau)
  - Best-checkpoint saving (by val accuracy)
  - Training curve plot saved to logs/
  - Early stopping if val loss doesn't improve

Usage:
    python train.py
    python train.py --epochs 100 --lr 5e-4 --batch 32
"""

import argparse
import time
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt

from config import (
    PROCESSED_DIR, CHECKPOINT_DIR, LOG_DIR,
    NUM_EPOCHS, LEARNING_RATE, BATCH_SIZE,
    CLASSES, RANDOM_SEED
)
from model import MotionGRU, save_checkpoint
from dataset import load_splits
from utils import get_device, seed_everything, Normalizer


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss   = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(y)
        preds       = logits.argmax(dim=-1)
        correct    += (preds == y).sum().item()
        total      += len(y)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss   = criterion(logits, y)

        total_loss += loss.item() * len(y)
        preds       = logits.argmax(dim=-1)
        correct    += (preds == y).sum().item()
        total      += len(y)

    return total_loss / total, correct / total


def plot_training_curves(history: dict, save_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#1e1e2e")
    for ax in [ax1, ax2]:
        ax.set_facecolor("#13131f")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#444")

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], color="#7ec8e3", label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   color="#f4a261", label="Val Loss")
    ax1.set_title("Loss", color="white")
    ax1.set_xlabel("Epoch", color="white")
    ax1.legend(facecolor="#222", labelcolor="white")

    ax2.plot(epochs, history["train_acc"], color="#7ec8e3", label="Train Acc")
    ax2.plot(epochs, history["val_acc"],   color="#2ecc71", label="Val Acc")
    ax2.set_title("Accuracy", color="white")
    ax2.set_xlabel("Epoch", color="white")
    ax2.set_ylim(0, 1)
    ax2.legend(facecolor="#222", labelcolor="white")

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[train] Training curves → {save_path}")


def train(
    processed_dir: Path = PROCESSED_DIR,
    checkpoint_dir: Path = CHECKPOINT_DIR,
    log_dir: Path = LOG_DIR,
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    batch_size: int = BATCH_SIZE,
    patience: int = 15,
):
    seed_everything(RANDOM_SEED)
    device = get_device()
    print(f"[train] Device : {device}")

    # ── Data ──────────────────────────────────────
    normalizer = Normalizer()
    splits = load_splits(processed_dir, normalizer)
    train_loader = splits["train_loader"]
    val_loader   = splits["val_loader"]

    # ── Model ─────────────────────────────────────
    model = MotionGRU().to(device)
    print(f"[train] Parameters: {model.count_parameters():,}")

    # ── Loss + Optimizer ──────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7)

    # ── Training loop ─────────────────────────────
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc  = 0.0
    best_val_loss = float("inf")
    stale_epochs  = 0

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best_model.pt"

    print(f"\n[train] Starting training for {num_epochs} epochs...\n")
    print(f"{'Epoch':>6} {'Train Loss':>11} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>9} {'LR':>9}")
    print("─" * 62)

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        v_loss, v_acc = evaluate(model, val_loader, criterion, device)

        scheduler.step(v_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        flag = ""
        if v_acc > best_val_acc:
            best_val_acc  = v_acc
            best_val_loss = v_loss
            stale_epochs  = 0
            save_checkpoint(model, optimizer, epoch, v_acc, best_path)
            flag = " ← best"
        else:
            stale_epochs += 1

        print(
            f"{epoch:>6} {t_loss:>11.4f} {t_acc:>9.1%} "
            f"{v_loss:>10.4f} {v_acc:>8.1%} "
            f"{current_lr:>9.2e}{flag}"
        )

        # Early stopping
        if stale_epochs >= patience:
            print(f"\n[train] Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    elapsed = time.time() - start_time
    print(f"\n[train] Finished in {elapsed:.0f}s")
    print(f"[train] Best val accuracy: {best_val_acc:.1%}")
    print(f"[train] Best model → {best_path}")

    # Save training log
    log_path = log_dir / "training_history.json"
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)

    # Plot curves
    plot_training_curves(history, log_dir / "training_curves.png")

    return best_val_acc


def main():
    parser = argparse.ArgumentParser(description="Train MotionGRU classifier")
    parser.add_argument("--epochs",   type=int,   default=NUM_EPOCHS)
    parser.add_argument("--lr",       type=float, default=LEARNING_RATE)
    parser.add_argument("--batch",    type=int,   default=BATCH_SIZE)
    parser.add_argument("--patience", type=int,   default=15,
                        help="Early stopping patience (epochs)")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    train(
        processed_dir=args.processed_dir,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
