#!/usr/bin/env python3
"""Plot BPP vs. mAP rate–distortion curves for detection and segmentation."""
from __future__ import annotations

import argparse
import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "rd_curve_data.csv"
METHOD_ORDER = [
    "Base Codec",
    "TransTIC",
    "LoRA",
    "Uncompressed",
]
MARKERS = ["o", "s", "^", "D", "P", "X", "v", "*"]
COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]
MARKER_MAP = {
    method: MARKERS[idx % len(MARKERS)] for idx, method in enumerate(METHOD_ORDER)
}
COLOR_MAP = {
    method: COLORS[idx % len(COLORS)] for idx, method in enumerate(METHOD_ORDER)
}


def load_rd_data(csv_path: Path) -> Dict[str, Dict[str, List[Tuple[int, float, float]]]]:
    """Return nested dict task -> method -> list of (quality, bpp, mAP)."""
    data: Dict[str, Dict[str, List[Tuple[int, float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                quality = int(float(row["Quality"]))
                bpp = float(row["BPP"])
                map_val = float(row["mAP"])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Malformed row: {row}") from exc
            method = row["Method"].strip()
            task = row["Task"].strip()
            data[task][method].append((quality, bpp, map_val))

    for task_dict in data.values():
        for entries in task_dict.values():
            entries.sort(key=lambda item: item[0])
    return data


def plot_task(
    ax: plt.Axes,
    task: str,
    task_data: Dict[str, List[Tuple[int, float, float]]],
    *,
    expected_points: int = 4,
) -> None:
    """Scatter/line plot for a single task."""
    ax.set_title(f"{task} BPP vs. mAP")

    for method in METHOD_ORDER:
        entries = task_data.get(method)
        if not entries:
            warnings.warn(f"No data for {method} ({task}), skipping plot entry")
            continue

        color = COLOR_MAP[method]
        marker = MARKER_MAP[method]

        if method == "Uncompressed":
            if len(entries) != 1:
                warnings.warn(
                    f"{method} ({task}) has {len(entries)} points, expected 1"
                )
            map_val = entries[0][2]
            ax.axhline(
                y=map_val,
                color=color,
                linestyle="--",
                linewidth=1.5,
                label=method,
            )
            continue

        _, bpps, maps = zip(*entries)
        if len(entries) != expected_points:
            warnings.warn(
                f"{method} ({task}) has {len(entries)} points, expected {expected_points}"
            )
        ax.plot(
            bpps,
            maps,
            marker=marker,
            color=color,
            linestyle="-",
            label=method,
        )

    ax.set_xlabel("Bits Per Pixel (BPP)")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RD curves from rd_curve_data.csv")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DATA_PATH,
        help="Path to rd_curve_data.csv (default: scripts/rd_curve_data.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "rd_curves.png",
        help="Path to save the generated figure (default: scripts/rd_curves.png)",
    )
    args = parser.parse_args()

    if not args.csv.is_file():
        sys.exit(f"CSV file not found: {args.csv}")

    data = load_rd_data(args.csv)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    plot_task(axes[0], "Detection", data.get("Detection", {}))
    axes[0].set_ylabel("mAP")
    plot_task(axes[1], "Segmentation", data.get("Segmentation", {}))

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.suptitle("Rate–Distortion Comparison across Methods")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"Saved RD curve figure to {args.output}")


if __name__ == "__main__":
    main()
