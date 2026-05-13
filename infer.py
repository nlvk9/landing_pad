import argparse
import sys
import time
import csv
from collections import deque
from pathlib import Path

import numpy as np
import torch
import requests

from config import (
    ESP32_DATA_URL, ESP32_POLL_HZ,
    FEATURE_COLS, CLASSES, IDX_TO_CLASS,
    WINDOW_SIZE, PROCESSED_DIR, CHECKPOINT_DIR
)
from model import load_checkpoint
from utils import get_device, Normalizer


# ─────────────────────────────────────────────
# TUNING PARAMETERS
# ─────────────────────────────────────────────

SWEEP_PROB_THRESHOLD = 0.70
SWEEP_MIN_MOTION = 15.0
STABLE_BIAS = 0.12


# ─────────────────────────────────────────────
# DISPLAY
# ─────────────────────────────────────────────

CLASS_COLORS = {
    "STABLE": "\033[92m",
    "SWEEP":  "\033[94m",
    "DRIFT":  "\033[93m",
    "JITTER": "\033[91m",
}
RESET = "\033[0m"
BOLD  = "\033[1m"


def render_prediction(pred_class: str, probs: np.ndarray, row: dict, count: int):
    color = CLASS_COLORS.get(pred_class, "")
    bar_width = 20

    conf_str = "  ".join(
        f"{cls}: {'█' * int(probs[i] * bar_width):<{bar_width}} {probs[i]:4.0%}"
        for i, cls in enumerate(CLASSES)
    )

    print(
        f"\r[{count:>6}] "
        f"{BOLD}{color}{pred_class:<8}{RESET}  "
        f"offX={row.get('offsetX', 0):+5.0f}  "
        f"offY={row.get('offsetY', 0):+5.0f}  "
        f"dist={row.get('distance', 0):5.0f}mm  "
        f"vel={row.get('velocity', 0):+6.3f}m/s",
        end="\n"
    )
    print(f"         Confidence: {conf_str}", end="\n")
    print(f"\033[2A", end="")


# ─────────────────────────────────────────────
# DATA SOURCE
# ─────────────────────────────────────────────

def esp32_stream(url: str, hz: float):
    interval = 1.0 / hz
    print(f"[infer] Connecting to {url} ...")

    try:
        requests.get(url, timeout=3.0).raise_for_status()
    except Exception as e:
        print(f"[ERROR] Cannot reach ESP32: {e}")
        sys.exit(1)

    print(f"[infer] Streaming at {hz} Hz.\n")

    while True:
        t0 = time.time()
        try:
            r = requests.get(url, timeout=2.0)
            data = r.json()
            data["timestamp"] = time.time()
            yield data
        except Exception as e:
            print(f"[WARN] {e}")

        sleep_t = interval - (time.time() - t0)
        if sleep_t > 0:
            time.sleep(sleep_t)


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────

class MotionClassifier:
    def __init__(self, checkpoint_path: Path, normalizer: Normalizer, window_size: int):
        self.window_size = window_size
        self.normalizer = normalizer
        self.device = get_device()
        self.buffer = deque(maxlen=window_size)

        self.model, ckpt = load_checkpoint(checkpoint_path, self.device)
        self.model.eval()

        self.prev_row = None

        print(f"[infer] Model loaded (val_acc={ckpt['val_acc']:.1%})")

    def _motion_magnitude(self, row: dict) -> float:
        if self.prev_row is None:
            return 0.0

        dx = float(row.get("offsetX", 0)) - float(self.prev_row.get("offsetX", 0))
        dy = float(row.get("offsetY", 0)) - float(self.prev_row.get("offsetY", 0))

        return abs(dx) + abs(dy)

    def push(self, row: dict):
        vec = np.array([row.get(f, 0.0) for f in FEATURE_COLS], dtype=np.float32)
        self.buffer.append(vec)

        motion = self._motion_magnitude(row)
        self.prev_row = row

        if len(self.buffer) < self.window_size:
            return None, None

        window = np.stack(list(self.buffer))
        window = self.normalizer.transform(window)

        x = torch.from_numpy(window).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        pred = int(np.argmax(probs))
        pred_class = IDX_TO_CLASS[pred]

        # ─────────────────────────────────────────────
        # POST-PROCESSING LOGIC (FIXED BEHAVIOR)
        # ─────────────────────────────────────────────
2
        stable_idx = CLASSES.index("STABLE")
        sweep_idx = CLASSES.index("SWEEP")

        # 1. Boost STABLE slightly (prevents jitter flipping)
        probs[stable_idx] += STABLE_BIAS
        probs = probs / probs.sum()

        # 2. SWEEP must be both confident AND physically real
        if pred_class == "SWEEP":
            if probs[sweep_idx] < SWEEP_PROB_THRESHOLD or motion < SWEEP_MIN_MOTION:
                pred_class = "STABLE"

        return pred_class, probs


# ─────────────────────────────────────────────
# INFERENCE LOOP
# ─────────────────────────────────────────────

def run_inference(
    source: str,
    checkpoint_path: Path,
    processed_dir: Path,
    esp32_url: str = ESP32_DATA_URL,
    esp32_hz: float = ESP32_POLL_HZ,
    csv_file: Path | None = None,
    csv_speed: float = 1.0,
    log_path: Path | None = None,
):

    norm_path = processed_dir / "normalizer.npz"
    if not norm_path.exists():
        print("[ERROR] Normalizer missing. Run dataset.py first.")
        sys.exit(1)

    normalizer = Normalizer.load(norm_path)
    classifier = MotionClassifier(checkpoint_path, normalizer, WINDOW_SIZE)

    if source == "esp32":
        stream = esp32_stream(esp32_url, esp32_hz)
    else:
        print("[ERROR] CSV mode removed in this simplified version")
        sys.exit(1)

    count = 0

    print("\n" + "─" * 80)
    print(f" Buffering {WINDOW_SIZE} samples before predictions...")
    print("─" * 80 + "\n")

    try:
        for row in stream:
            pred_class, probs = classifier.push(row)
            count += 1

            if pred_class is None:
                print(f"\rBuffer: {len(classifier.buffer)}/{WINDOW_SIZE}", end="")
                continue

            render_prediction(pred_class, probs, row, count)

    except KeyboardInterrupt:
        print("\n\nStopped.")
        print(f"Processed {count} samples.")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["esp32"], default="esp32")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best_model.pt")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--url", type=str, default=ESP32_DATA_URL)
    parser.add_argument("--hz", type=float, default=ESP32_POLL_HZ)

    args = parser.parse_args()

    if not args.checkpoint.exists():
        print("[ERROR] Missing checkpoint")
        sys.exit(1)

    run_inference(
        source=args.source,
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        esp32_url=args.url,
        esp32_hz=args.hz,
    )


if __name__ == "__main__":
    main()