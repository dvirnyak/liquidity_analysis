"""Classical VaR vs liquidity-adjusted VaR using L2 spread and depth."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from liquidity_risk.config import FIGURES_DIR, TABLES_DIR, load_config
from liquidity_risk.plotting.style import PALETTE, save_figure, set_style
from liquidity_risk.plotting.timeseries import downsample_for_plot, format_time_axis


def historical_var(returns: pd.Series, alpha: float = 0.05) -> float:
    return -np.quantile(returns.dropna(), alpha)


def compute_var_panel(
    df: pd.DataFrame,
    position: float = 10.0,
    alpha: float = 0.05,
    window: int = 252,
) -> pd.DataFrame:
    r = df["return"]
    spread = df["spread"]
    depth = df["total_depth_topk"]
    ts = pd.to_datetime(df["timestamp"], utc=True)

    rows = []
    for i in range(window, len(df)):
        rw = r.iloc[i - window : i]
        sw = spread.iloc[i - window : i]
        dw = depth.iloc[i - window : i]
        var_c = historical_var(rw, alpha)
        mid_i = float(df["mid_price"].iloc[i])
        rel_half = (sw.mean() / 2) / max(mid_i, 1.0)
        depth_mean = max(float(dw.mean()), 1e-6)
        impact_coef = 1e-5
        liq = rel_half + impact_coef * (position / depth_mean)
        rows.append(
            {
                "timestamp": ts.iloc[i],
                "var_classical": var_c,
                "var_liquidity_adjusted": var_c + liq,
                "liquidity_cost": liq,
            }
        )
    return pd.DataFrame(rows)


def run_experiment(df: pd.DataFrame, cfg: dict | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    set_style()
    alpha = 1 - cfg.get("var_confidence", 0.95)
    position = cfg.get("portfolio_size", 10.0)
    window = min(cfg.get("rolling_window", 60) * 4, 500)
    max_pts = cfg.get("plot_max_points", 8000)

    panel = compute_var_panel(df, position=position, alpha=alpha, window=window)
    panel.to_csv(TABLES_DIR / "risk_var_panel.csv", index=False)

    tdf = df.copy()
    tdf["timestamp"] = pd.to_datetime(tdf["timestamp"], utc=True)
    stress_q = tdf["relative_spread"].quantile(cfg.get("stress_spread_quantile", 0.9))
    normal_q = tdf["relative_spread"].quantile(cfg.get("normal_spread_quantile", 0.5))

    merged = panel.merge(
        tdf[["timestamp", "relative_spread"]], on="timestamp", how="left"
    )
    stress_mask = merged["relative_spread"] >= stress_q
    normal_mask = merged["relative_spread"] <= normal_q

    summary = pd.DataFrame(
        {
            "regime": ["normal", "stress", "full"],
            "classical_var": [
                merged.loc[normal_mask, "var_classical"].mean(),
                merged.loc[stress_mask, "var_classical"].mean(),
                merged["var_classical"].mean(),
            ],
            "liquidity_adjusted_var": [
                merged.loc[normal_mask, "var_liquidity_adjusted"].mean(),
                merged.loc[stress_mask, "var_liquidity_adjusted"].mean(),
                merged["var_liquidity_adjusted"].mean(),
            ],
            "liquidity_buffer": [
                merged.loc[normal_mask, "liquidity_cost"].mean(),
                merged.loc[stress_mask, "liquidity_cost"].mean(),
                merged["liquidity_cost"].mean(),
            ],
        }
    )
    summary.to_csv(TABLES_DIR / "risk_var_summary.csv", index=False)

    plot_df = downsample_for_plot(panel, max_points=max_pts)
    t = pd.to_datetime(plot_df["timestamp"], utc=True)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(t, plot_df["var_classical"] * 1e4, color=PALETTE["normal"],
            lw=1.2, label="Classical VaR")
    ax.plot(t, plot_df["var_liquidity_adjusted"] * 1e4, color=PALETTE["stress"],
            lw=1.2, label="L-VaR (L2-adjusted)")
    ax.fill_between(
        t,
        plot_df["var_classical"] * 1e4,
        plot_df["var_liquidity_adjusted"] * 1e4,
        color=PALETTE["depth"],
        alpha=0.25,
        label="Liquidity buffer",
    )
    ax.set_ylabel("VaR (bps)")
    ax.set_title("Classical vs liquidity-adjusted VaR over time (L2 spread & depth)")
    ax.legend(loc="upper right")
    format_time_axis(ax)
    save_figure("risk_var_comparison", FIGURES_DIR)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(summary))
    w = 0.28
    ax.bar(x - w, summary["classical_var"] * 1e4, w, label="Classical", color=PALETTE["normal"])
    ax.bar(x, summary["liquidity_adjusted_var"] * 1e4, w, label="L-VaR", color=PALETTE["stress"])
    ax.bar(x + w, summary["liquidity_buffer"] * 1e4, w, label="Liq. buffer", color=PALETTE["depth"])
    ax.set_xticks(x)
    ax.set_xticklabels(summary["regime"])
    ax.set_ylabel("VaR (bps)")
    ax.set_title("VaR components by L2 liquidity regime")
    ax.legend()
    save_figure("risk_var_by_regime", FIGURES_DIR)

    return {"panel": panel, "summary": summary}
