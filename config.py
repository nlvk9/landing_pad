"""
config.py — Central configuration for all scripts.
Edit this file to change ESP32 IP, model hyperparameters, paths, etc.
"""

from pathlib import Path

# ─────────────────────────────────────────────
# ESP32 Settings
# ─────────────────────────────────────────────
ESP32_IP = "192.168.2.89/data"
# ESP32_IP = "172.20.10.2/data"
ESP32_DATA_URL = f"http://{ESP32_IP}"
ESP32_POLL_HZ = 10                  # How many times per second to poll /data

# ─────────────────────────────────────────────
# Data / Paths
# ─────────────────────────────────────────────
DATA_DIR        = Path("data")
RAW_DIR         = DATA_DIR / "raw"
LABELED_DIR     = DATA_DIR / "labeled"
PROCESSED_DIR   = DATA_DIR / "processed"
CHECKPOINT_DIR  = Path("checkpoints")
LOG_DIR         = Path("logs")

for _d in [RAW_DIR, LABELED_DIR, PROCESSED_DIR, CHECKPOINT_DIR, LOG_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Feature columns (order matters — model input)
# ─────────────────────────────────────────────
FEATURE_COLS = ["offsetX", "offsetY", "distance", "velocity"]
LABEL_COL    = "label"

# ─────────────────────────────────────────────
# Motion classes (order = class index)
# ─────────────────────────────────────────────
CLASSES = ["STABLE", "SWEEP", "DRIFT", "JITTER"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

# ─────────────────────────────────────────────
# Sliding window
# ─────────────────────────────────────────────
WINDOW_SIZE  = 20    # timesteps per sample (20 × 100ms = 2 seconds of history)
WINDOW_STEP  = 5     # stride between windows (overlap = WINDOW_SIZE - WINDOW_STEP)

# ─────────────────────────────────────────────
# Model hyperparameters
# ─────────────────────────────────────────────
INPUT_SIZE   = len(FEATURE_COLS)   # 4 features
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
DROPOUT      = 0.3

# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────
BATCH_SIZE      = 64
LEARNING_RATE   = 1e-3
NUM_EPOCHS      = 60
TRAIN_SPLIT     = 0.75
VAL_SPLIT       = 0.15
# TEST_SPLIT = 1 - TRAIN_SPLIT - VAL_SPLIT = 0.10

RANDOM_SEED     = 42

# ─────────────────────────────────────────────
# Auto-label thresholds (used by autolabel.py)
# ─────────────────────────────────────────────
# These define rule-based labeling based on statistical properties
# of each window. Tune these to match your actual hardware behavior.
    # Max std of offsetX+Y combined to be called STABLE
AUTOLABEL = {
    "stable_max_std": 3.0,

    # Min std of offsetX, and ratio of X-std to Y-std to be called SWEEP
    "sweep_min_x_std": 8.0,
    "sweep_xy_ratio":  2.5,   # x_std must be sweep_xy_ratio × y_std

    # Min total displacement (net drift) over window to be called DRIFT
    "drift_min_displacement": 15.0,

    # If none of the above match → JITTER
}
