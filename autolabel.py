"""
autolabel.py — Rule-based auto-labeling for bootstrapping a training dataset.

Labels each row based on a sliding window of surrounding rows using simple
statistical rules derived from the motion definitions. Tune thresholds in
config.py → AUTOLABEL.

Usage:
    python autolabel.py --input data/raw/session_01.csv --output data/labeled/session_01.csv
    python autolabel.py --input data/raw/ --output data/labeled/   # batch mode
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from config import FEATURE_COLS, AUTOLABEL, WINDOW_SIZE, CLASSES
from utils import load_raw_csv


def classify_window(window: pd.DataFrame) -> str:
    """
    Apply motion rules to a single window (DataFrame slice).
    Returns one of: STABLE, SWEEP, DRIFT, JITTER
    """
    ox = window["offsetX"].values.astype(float)
    oy = window["offsetY"].values.astype(float)

    std_x = float(np.std(ox))
    std_y = float(np.std(oy))
    std_xy = float(np.std(np.sqrt(ox**2 + oy**2)))

    # Net displacement from start to end of window
    disp_x = float(ox[-1] - ox[0])
    disp_y = float(oy[-1] - oy[0])
    net_displacement = float(np.sqrt(disp_x**2 + disp_y**2))

    cfg = AUTOLABEL

    # ── STABLE ──────────────────────────────────────────
    # Combined motion standard deviation is small
    if std_xy <= cfg["stable_max_std"]:
        return "STABLE"

    # ── SWEEP ────────────────────────────────────────────
    # Strong X motion, relatively quiet Y, and X std is large
    if (
        std_x >= cfg["sweep_min_x_std"]
        and std_x >= cfg["sweep_xy_ratio"] * max(std_y, 0.1)
    ):
        return "SWEEP"

    # ── DRIFT ────────────────────────────────────────────
    # Slow but consistent directional movement: large net displacement
    # relative to the variance (i.e., it moves but doesn't oscillate much)
    if net_displacement >= cfg["drift_min_displacement"]:
        # Extra check: drift should be relatively smooth, not noisy
        # High displacement + low variance = drift
        # (JITTER would have high variance but low net displacement)
        if std_xy < net_displacement * 1.5:
            return "DRIFT"

    # ── JITTER ───────────────────────────────────────────
    # Catch-all: high variance but no clear directional pattern
    return "JITTER"


def autolabel_dataframe(df: pd.DataFrame, window_size: int) -> pd.DataFrame:
    """
    Label each row of df using a centered sliding window.
    Rows at the edges (where a full window isn't available) are labeled
    using an asymmetric window clamped to available data.
    """
    n = len(df)
    labels = []
    half = window_size // 2

    for i in tqdm(range(n), desc="Labeling", unit="rows"):
        start = max(0, i - half)
        end   = min(n, i + half + 1)
        window = df.iloc[start:end]
        labels.append(classify_window(window))

    df = df.copy()
    df["label"] = labels
    return df


def process_file(input_path: Path, output_path: Path, window_size: int):
    print(f"[autolabel] {input_path.name} → {output_path.name}")
    df = load_raw_csv(input_path)

    if len(df) < window_size:
        print(f"  [WARN] Only {len(df)} rows — less than window_size={window_size}. Skipping.")
        return

    labeled = autolabel_dataframe(df, window_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(output_path, index=False)

    # Print distribution
    dist = labeled["label"].value_counts()
    total = len(labeled)
    print(f"  Rows: {total}")
    for cls in CLASSES:
        n = dist.get(cls, 0)
        pct = 100 * n / total
        print(f"    {cls:<8} {n:>5} ({pct:5.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Rule-based auto-labeling for motion CSVs")
    parser.add_argument("--input",  type=Path, required=True,
                        help="Input CSV file or directory of CSVs")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output CSV file or directory")
    parser.add_argument("--window", type=int, default=WINDOW_SIZE,
                        help=f"Window size for labeling context (default: {WINDOW_SIZE})")
    args = parser.parse_args()

    if args.input.is_dir():
        csvs = sorted(args.input.glob("*.csv"))
        if not csvs:
            print(f"[ERROR] No CSV files found in {args.input}")
            return
        args.output.mkdir(parents=True, exist_ok=True)
        for csv_path in csvs:
            out_path = args.output / csv_path.name
            process_file(csv_path, out_path, args.window)
    else:
        process_file(args.input, args.output, args.window)

    print("\n[autolabel] Done.")


if __name__ == "__main__":
    main()
