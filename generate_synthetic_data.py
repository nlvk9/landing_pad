"""
generate_synthetic_data.py — Generate synthetic labeled data for testing.

This lets you validate the entire pipeline (dataset → train → evaluate → infer)
WITHOUT needing an ESP32 connected. Produces realistic-looking motion patterns.

Usage:
    python generate_synthetic_data.py --output data/labeled/synthetic_01.csv --rows 2000
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from config import CLASSES, FEATURE_COLS


def generate_stable(n: int, rng) -> np.ndarray:
    """Laser holds nearly still — tiny Gaussian noise."""
    ox  = rng.normal(5, 2, n)
    oy  = rng.normal(-3, 2, n)
    d   = rng.normal(500, 10, n)
    vel = rng.normal(0, 0.01, n)
    return np.stack([ox, oy, d, vel], axis=1)


def generate_sweep(n: int, rng) -> np.ndarray:
    """Smooth sinusoidal left-right sweep in X."""
    t   = np.linspace(0, 4 * np.pi, n)
    ox  = 30 * np.sin(t) + rng.normal(0, 1.5, n)
    oy  = rng.normal(0, 2, n)
    d   = rng.normal(500, 8, n)
    vel = rng.normal(0, 0.05, n)
    return np.stack([ox, oy, d, vel], axis=1)


def generate_drift(n: int, rng) -> np.ndarray:
    """Slow monotonic drift across the frame."""
    ox  = np.linspace(-20, 20, n) + rng.normal(0, 2, n)
    oy  = np.linspace(5, -10, n)  + rng.normal(0, 2, n)
    d   = np.linspace(450, 550, n) + rng.normal(0, 5, n)
    vel = np.full(n, 0.08) + rng.normal(0, 0.01, n)
    return np.stack([ox, oy, d, vel], axis=1)


def generate_jitter(n: int, rng) -> np.ndarray:
    """High-variance random noise — tracking instability."""
    ox  = rng.normal(0, 15, n)
    oy  = rng.normal(0, 12, n)
    d   = rng.normal(500, 30, n)
    vel = rng.normal(0, 0.3, n)
    return np.stack([ox, oy, d, vel], axis=1)


GENERATORS = {
    "STABLE": generate_stable,
    "SWEEP":  generate_sweep,
    "DRIFT":  generate_drift,
    "JITTER": generate_jitter,
}


def generate(output: Path, rows_per_class: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    all_rows = []
    t = 0.0
    dt = 0.1  # 10 Hz

    for label in CLASSES:
        gen_fn = GENERATORS[label]
        data   = gen_fn(rows_per_class, rng)
        for i in range(rows_per_class):
            row = {"timestamp": round(t, 3), "label": label}
            for j, col in enumerate(FEATURE_COLS):
                row[col] = round(float(data[i, j]), 4)
            all_rows.append(row)
            t += dt
        t += 5.0  # gap between classes

    df = pd.DataFrame(all_rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"[synthetic] Generated {len(df)} rows → {output}")
    print(f"  Columns: {list(df.columns)}")
    for label in CLASSES:
        n = (df["label"] == label).sum()
        print(f"  {label:<8} {n} rows")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic labeled motion data")
    parser.add_argument("--output", type=Path, default=Path("data/labeled/synthetic_01.csv"))
    parser.add_argument("--rows",   type=int,  default=500, help="Rows per class (default: 500)")
    parser.add_argument("--seed",   type=int,  default=42)
    args = parser.parse_args()

    generate(args.output, args.rows, args.seed)


if __name__ == "__main__":
    main()
