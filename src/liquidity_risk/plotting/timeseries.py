"""Time-axis helpers for publication plots."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def ensure_timestamp(series_or_df) -> pd.Series:
    """Return UTC datetime Series for plotting."""
    if isinstance(series_or_df, pd.DataFrame):
        if "timestamp" in series_or_df.columns:
            return pd.to_datetime(series_or_df["timestamp"], utc=True)
        if isinstance(series_or_df.index, pd.DatetimeIndex):
            return pd.Series(series_or_df.index, index=series_or_df.index)
    if isinstance(series_or_df.index, pd.DatetimeIndex):
        return pd.Series(series_or_df.index, index=series_or_df.index)
    return pd.to_datetime(series_or_df, utc=True)


def downsample_for_plot(
    df: pd.DataFrame,
    max_points: int = 8000,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """Thin dense L2 series for readable time-series plots."""
    out = df.copy()
    if time_col in out.columns:
        out = out.sort_values(time_col)
    elif isinstance(out.index, pd.DatetimeIndex):
        out = out.sort_index()
    if len(out) <= max_points:
        return out
    step = max(1, len(out) // max_points)
    return out.iloc[::step].copy()


def format_time_axis(ax, rotation: int = 25) -> None:
    """Apply readable datetime ticks."""
    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.tick_params(axis="x", rotation=rotation)
    ax.set_xlabel("Time (UTC)")


def plot_dual_timeseries(
    ax,
    t: pd.Series,
    y1: pd.Series,
    y2: pd.Series,
    label1: str,
    label2: str,
    color1: str = "C0",
    color2: str = "C1",
    alpha: float = 0.85,
) -> None:
    ax.plot(t, y1, color=color1, lw=0.9, alpha=alpha, label=label1)
    ax2 = ax.twinx()
    ax2.plot(t, y2, color=color2, lw=0.9, alpha=alpha, label=label2)
    ax.set_ylabel(label1, color=color1)
    ax2.set_ylabel(label2, color=color2)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
