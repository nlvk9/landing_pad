"""
model.py — GRU-based sequence classifier for motion type.

Architecture:
  Input  : (batch, WINDOW_SIZE, INPUT_SIZE)  — time-series features
  GRU    : 2-layer bidirectional GRU
  Head   : Linear → 4 logits
  Output : (batch, NUM_CLASSES) logits (use CrossEntropyLoss during training)

Design rationale:
  - GRU is preferred over LSTM for small datasets: fewer parameters, faster convergence
  - Bidirectional: lets the model use future context within the window
  - Dropout between GRU layers to regularize
  - Simple linear head (no attention needed at this scale)
"""

import torch
import torch.nn as nn
from pathlib import Path

from config import INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, NUM_CLASSES


class MotionGRU(nn.Module):
    """
    Bidirectional GRU classifier for laser dot motion patterns.

    Args:
        input_size  : Number of input features per timestep (default: 4)
        hidden_size : GRU hidden units per direction (default: 64)
        num_layers  : Stacked GRU layers (default: 2)
        num_classes : Output classes (default: 4)
        dropout     : Dropout probability (default: 0.3)
    """

    def __init__(
        self,
        input_size:  int = INPUT_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        num_layers:  int = NUM_LAYERS,
        num_classes: int = NUM_CLASSES,
        dropout:     float = DROPOUT,
    ):
        super().__init__()

        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.num_classes = num_classes

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Bidirectional doubles the hidden dim
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        for p in self.classifier.parameters():
            if p.dim() >= 2:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_size)
        Returns logits: (batch, num_classes)
        """
        # gru_out: (batch, seq_len, hidden*2)
        gru_out, _ = self.gru(x)

        # Use last timestep's output (captures full sequence history)
        last = gru_out[:, -1, :]               # (batch, hidden*2)
        last = self.dropout(last)

        logits = self.classifier(last)          # (batch, num_classes)
        return logits

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Convenience method: returns (class_indices, probabilities).
        x: (batch, seq_len, input_size) or (seq_len, input_size) — auto-unsqueezes.
        """
        was_single = x.dim() == 2
        if was_single:
            x = x.unsqueeze(0)

        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs  = torch.softmax(logits, dim=-1)
            preds  = probs.argmax(dim=-1)

        if was_single:
            return preds[0], probs[0]
        return preds, probs

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────

def save_checkpoint(model: MotionGRU, optimizer, epoch: int, val_acc: float, path: Path):
    torch.save({
        "epoch":    epoch,
        "val_acc":  val_acc,
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": {
            "input_size":  model.input_size,
            "hidden_size": model.hidden_size,
            "num_layers":  model.num_layers,
            "num_classes": model.num_classes,
        }
    }, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[MotionGRU, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg  = ckpt["config"]
    model = MotionGRU(**cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return model, ckpt


if __name__ == "__main__":
    # Quick sanity check
    m = MotionGRU()
    print(f"MotionGRU parameters: {m.count_parameters():,}")
    x = torch.randn(8, 20, 4)   # batch=8, seq=20, features=4
    logits = m(x)
    print(f"Input  shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    assert logits.shape == (8, 4)
    print("Model sanity check passed ✓")
