"""
label_tool.py — Interactive manual labeling tool.

Shows a scrollable plot of offsetX/offsetY over time. You select a time range
and assign a class label to it. Saves results to a labeled CSV.

Controls:
  - Left-click + drag to select a time region
  - Press 0/1/2/3 to label selected region as STABLE/SWEEP/DRIFT/JITTER
  - Press 'u' to undo last label
  - Press 's' to save and quit
  - Press 'q' to quit without saving
  - Press Left/Right arrow to pan the view
  - Press +/- to zoom

Usage:
    python label_tool.py --input data/raw/session_01.csv --output data/labeled/session_01.csv
"""

import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import SpanSelector
from pathlib import Path

from config import CLASSES, CLASS_TO_IDX
from utils import load_raw_csv


CLASS_COLORS = {
    "STABLE": "#2ecc71",
    "SWEEP":  "#3498db",
    "DRIFT":  "#e67e22",
    "JITTER": "#e74c3c",
}


class LabelTool:
    def __init__(self, df: pd.DataFrame, output_path: Path):
        self.df = df.copy()
        self.output_path = output_path
        self.t = df["timestamp"].values
        self.t_rel = self.t - self.t[0]      # relative seconds from start
        self.ox = df["offsetX"].values
        self.oy = df["offsetY"].values

        # label column: start as NaN
        if "label" not in self.df.columns:
            self.df["label"] = pd.NA
        self.labels = self.df["label"].tolist()

        self.history = []   # for undo: list of (start_idx, end_idx, prev_labels)
        self.selected_range = None  # (xmin, xmax) in time units

        self._build_ui()

    def _build_ui(self):
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
        self.fig.patch.set_facecolor("#1e1e2e")
        for ax in [self.ax1, self.ax2]:
            ax.set_facecolor("#13131f")
            ax.tick_params(colors="white")
            ax.spines[:].set_color("#444")

        self.fig.suptitle(
            "Laser Motion Labeling Tool\n"
            "Drag to select region | Keys: [0]STABLE [1]SWEEP [2]DRIFT [3]JITTER | [u]ndo [s]ave [q]uit",
            color="white", fontsize=10
        )

        # Plot lines
        self.line_ox, = self.ax1.plot(self.t_rel, self.ox, color="#7ec8e3", lw=0.8, label="offsetX")
        self.ax1.set_ylabel("offsetX (px)", color="white")
        self.ax1.legend(facecolor="#222", labelcolor="white", loc="upper right")
        self.ax1.axhline(0, color="#444", lw=0.5)

        self.line_oy, = self.ax2.plot(self.t_rel, self.oy, color="#f4a261", lw=0.8, label="offsetY")
        self.ax2.set_ylabel("offsetY (px)", color="white")
        self.ax2.set_xlabel("Time (s)", color="white")
        self.ax2.legend(facecolor="#222", labelcolor="white", loc="upper right")
        self.ax2.axhline(0, color="#444", lw=0.5)

        # Colored label patches overlay
        self.patch_artists = []
        self._redraw_patches()

        # SpanSelector for selecting regions
        self.span1 = SpanSelector(
            self.ax1, self._on_select, "horizontal",
            useblit=True, props=dict(alpha=0.3, facecolor="#ffffff"),
            interactive=True
        )

        # Legend
        legend_patches = [
            mpatches.Patch(color=c, label=f"[{i}] {name}")
            for i, (name, c) in enumerate(CLASS_COLORS.items())
        ]
        self.fig.legend(
            handles=legend_patches, loc="lower center", ncol=4,
            facecolor="#222", labelcolor="white", fontsize=9,
            framealpha=0.8
        )

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._update_title()
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.12)

    def _on_select(self, xmin, xmax):
        if abs(xmax - xmin) < 0.01:
            return
        self.selected_range = (xmin, xmax)
        self._update_title()

    def _on_key(self, event):
        if event.key in ["0", "1", "2", "3"]:
            idx = int(event.key)
            if self.selected_range is None:
                print("[WARN] No region selected. Drag to select first.")
                return
            self._apply_label(CLASSES[idx])

        elif event.key == "u":
            self._undo()

        elif event.key == "s":
            self._save()
            plt.close()

        elif event.key == "q":
            print("[label_tool] Quit without saving.")
            plt.close()

    def _time_to_idx(self, t_val):
        """Convert relative timestamp to DataFrame index."""
        idx = np.searchsorted(self.t_rel, t_val)
        return int(np.clip(idx, 0, len(self.df) - 1))

    def _apply_label(self, label: str):
        xmin, xmax = self.selected_range
        i0 = self._time_to_idx(xmin)
        i1 = self._time_to_idx(xmax)
        if i0 >= i1:
            return

        prev = self.labels[i0:i1].copy()
        self.history.append((i0, i1, prev))

        for i in range(i0, i1):
            self.labels[i] = label

        n = i1 - i0
        print(f"  Labeled rows {i0}–{i1} ({n} rows) as '{label}'")
        self._redraw_patches()
        self._update_title()
        self.fig.canvas.draw_idle()

    def _undo(self):
        if not self.history:
            print("[WARN] Nothing to undo.")
            return
        i0, i1, prev = self.history.pop()
        for i, lbl in zip(range(i0, i1), prev):
            self.labels[i] = lbl
        print(f"  Undid label on rows {i0}–{i1}")
        self._redraw_patches()
        self._update_title()
        self.fig.canvas.draw_idle()

    def _redraw_patches(self):
        for p in self.patch_artists:
            p.remove()
        self.patch_artists.clear()

        # Group consecutive same-label rows into patches
        i = 0
        n = len(self.labels)
        while i < n:
            lbl = self.labels[i]
            if pd.isna(lbl) or lbl is pd.NA:
                i += 1
                continue
            j = i
            while j < n and self.labels[j] == lbl:
                j += 1
            color = CLASS_COLORS.get(lbl, "#ffffff")
            t0 = self.t_rel[i]
            t1 = self.t_rel[j - 1]
            for ax in [self.ax1, self.ax2]:
                p = ax.axvspan(t0, t1, alpha=0.25, color=color, zorder=0)
                self.patch_artists.append(p)
            i = j

    def _update_title(self):
        labeled = sum(1 for l in self.labels if not pd.isna(l) and l is not pd.NA)
        total = len(self.labels)
        pct = 100 * labeled / total if total > 0 else 0
        sel_str = ""
        if self.selected_range:
            sel_str = f"  |  Selection: {self.selected_range[0]:.1f}s – {self.selected_range[1]:.1f}s"
        self.ax1.set_title(
            f"Labeled: {labeled}/{total} ({pct:.0f}%){sel_str}",
            color="#aaa", fontsize=9
        )

    def _save(self):
        self.df["label"] = self.labels
        labeled_count = self.df["label"].notna().sum()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Only save labeled rows
        out = self.df.dropna(subset=["label"])
        out.to_csv(self.output_path, index=False)
        print(f"\n[label_tool] Saved {labeled_count} labeled rows → {self.output_path}")

        dist = out["label"].value_counts()
        for cls in CLASSES:
            n = dist.get(cls, 0)
            print(f"  {cls:<8} {n}")

    def run(self):
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Interactive motion labeling tool")
    parser.add_argument("--input",  type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = load_raw_csv(args.input)
    print(f"[label_tool] Loaded {len(df)} rows from {args.input}")
    print(f"[label_tool] Time span: {df['timestamp'].max() - df['timestamp'].min():.1f}s")
    print()

    tool = LabelTool(df, args.output)
    tool.run()


if __name__ == "__main__":
    main()
