"""
Experiment 1: Liquidity vs volatility (L2 features, time-indexed plots).
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests

from liquidity_risk.config import FIGURES_DIR, TABLES_DIR, load_config
from liquidity_risk.plotting.style import PALETTE, save_figure, set_style
from liquidity_risk.plotting.timeseries import (
    downsample_for_plot,
    ensure_timestamp,
    format_time_axis,
)


def _time_series_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_t"] = ensure_timestamp(out)
    return out.sort_values("_t")


def rolling_correlations(df: pd.DataFrame, window: int = 120) -> pd.DataFrame:
    tdf = _time_series_df(df)
    out = pd.DataFrame({"timestamp": tdf["_t"].values})
    out["corr_spread_vol"] = tdf["relative_spread"].rolling(window).corr(
        tdf["realized_volatility"]
    )
    out["corr_depth_vol"] = (-tdf["total_depth_topk"]).rolling(window).corr(
        tdf["realized_volatility"]
    )
    out["corr_imbalance_ret"] = tdf["imbalance"].rolling(window).corr(tdf["return"])
    return out


def lagged_volatility_regression(df: pd.DataFrame):
    reg_df = df.dropna(
        subset=["future_volatility", "relative_spread", "total_depth_topk", "imbalance"]
    ).copy()
    reg_df["log_depth"] = np.log(reg_df["total_depth_topk"].clip(lower=1e-8))
    X = reg_df[["relative_spread", "log_depth", "imbalance"]].shift(1)
    y = reg_df["future_volatility"]
    valid = X.notna().all(axis=1) & y.notna()
    return sm.OLS(y.loc[valid], sm.add_constant(X.loc[valid])).fit()


def granger_tests(df: pd.DataFrame, maxlag: int = 5) -> dict[str, Any]:
    cols = ["future_volatility", "relative_spread", "total_depth_topk"]
    sub = df[cols].dropna()
    results = {}
    if len(sub) < maxlag + 50:
        return results
    for cause, label in [
        (["future_volatility", "relative_spread"], "spread_to_vol"),
        (["future_volatility", "total_depth_topk"], "depth_to_vol"),
    ]:
        try:
            gc = grangercausalitytests(sub[cause], maxlag=maxlag, verbose=False)
            pvals = [gc[lag][0]["ssr_ftest"][1] for lag in range(1, maxlag + 1)]
            results[label] = {"min_pvalue": float(min(pvals)), "pvalues_by_lag": pvals}
        except Exception:
            pass
    return results


def run_experiment(df: pd.DataFrame, cfg: dict | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    set_style()
    window = cfg.get("rolling_window", 120)
    max_pts = cfg.get("plot_max_points", 8000)

    tdf = _time_series_df(df)
    rcorr = rolling_correlations(df, window=window)
    ols = lagged_volatility_regression(df)
    gc = granger_tests(df)

    with open(TABLES_DIR / "exp1_lagged_vol_regression.txt", "w") as f:
        f.write(ols.summary().as_text())
    with open(TABLES_DIR / "exp1_granger.json", "w") as f:
        json.dump(gc, f, indent=2)

    sub = downsample_for_plot(
        tdf.dropna(subset=["realized_volatility", "relative_spread"]),
        max_points=max_pts,
    )
    t = sub["_t"]
    rs = sub["relative_spread"] * 1e4  # bps
    vol = sub["realized_volatility"] * 1e4

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    axes[0].plot(t, rs, color=PALETTE["spread"], lw=0.8, label="Relative spread (bps)")
    axes[0].set_ylabel("Spread (bps)")
    axes[0].legend(loc="upper left")
    axes[1].plot(t, vol, color=PALETTE["vol"], lw=0.8, label="Realized volatility (bps)")
    axes[1].set_ylabel("Vol (bps)")
    axes[1].legend(loc="upper left")
    format_time_axis(axes[1])
    fig.suptitle("L2 liquidity vs realized volatility (BTCUSDT)", y=1.01)
    save_figure("exp1_spread_vs_volatility", FIGURES_DIR)

    rc = downsample_for_plot(rcorr.dropna(), max_points=max_pts)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    tt = pd.to_datetime(rc["timestamp"], utc=True)
    ax.plot(tt, rc["corr_spread_vol"], label="Spread ↔ Vol", color=PALETTE["spread"], lw=1)
    ax.plot(tt, rc["corr_depth_vol"], label="(−Depth) ↔ Vol", color=PALETTE["depth"], lw=1)
    ax.plot(
        tt, rc["corr_imbalance_ret"], label="Imbalance ↔ Return",
        color=PALETTE["imbalance"], lw=1, alpha=0.85,
    )
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.axhline(0.3, color="gray", lw=0.5, ls=":")
    ax.axhline(-0.3, color="gray", lw=0.5, ls=":")
    ax.set_ylim(-1, 1)
    ax.set_title(f"Rolling correlations (L2 features, window={window})")
    ax.legend(loc="upper right", ncol=3)
    format_time_axis(ax)
    save_figure("exp1_rolling_correlation", FIGURES_DIR)

    vol_thresh = tdf["realized_volatility"].quantile(0.95)
    spike = tdf["realized_volatility"] >= vol_thresh
    sub2 = downsample_for_plot(tdf, max_points=max_pts)
    t2 = sub2["_t"]

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(t2, sub2["realized_volatility"] * 1e4, color=PALETTE["vol"], lw=0.9, label="Realized vol")
    ax2 = ax.twinx()
    ax2.fill_between(
        t2, 0, sub2["relative_spread"] * 1e4,
        color=PALETTE["spread"], alpha=0.2, label="Relative spread",
    )
    spike_t = tdf.loc[spike, "_t"]
    spike_v = tdf.loc[spike, "realized_volatility"] * 1e4
    ax.scatter(spike_t, spike_v, s=18, c=PALETTE["stress"], zorder=5,
               label="Vol spikes (≥95th pct)", alpha=0.7)
    ax.set_ylabel("Realized vol (bps)")
    ax2.set_ylabel("Spread (bps)", color=PALETTE["spread"])
    ax.set_title("Volatility spikes with L2 spread overlay")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="upper left")
    format_time_axis(ax)
    save_figure("exp1_vol_spikes_liquidity", FIGURES_DIR)

    return {"rolling_correlations": rcorr, "ols": ols, "granger": gc}
