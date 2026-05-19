"""Publication-quality matplotlib styling."""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns


PALETTE = {
    "spread": "#2563eb",
    "vol": "#dc2626",
    "depth": "#059669",
    "imbalance": "#7c3aed",
    "lambda": "#ea580c",
    "stress": "#dc2626",
    "normal": "#2563eb",
}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.85)
    plt.rcParams.update(
        {
            "figure.figsize": (12, 5),
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "lines.linewidth": 1.2,
            "font.family": "sans-serif",
        }
    )


def save_figure(name: str, figures_dir) -> None:
    path = figures_dir / f"{name}.png"
    plt.savefig(path)
    plt.close()
    return path
