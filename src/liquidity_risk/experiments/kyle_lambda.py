"""
Experiment 2: Kyle λ from L2-aligned signed aggTrade flow.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from liquidity_risk.config import FIGURES_DIR, TABLES_DIR, load_config
from liquidity_risk.plotting.style import PALETTE, save_figure, set_style
from liquidity_risk.plotting.timeseries import (
    downsample_for_plot,
    ensure_timestamp,
    format_time_axis,
)


def estimate_kyle_lambda(returns: pd.Series, signed_volume: pd.Series):
    df = pd.DataFrame({"r": returns, "q": signed_volume}).dropna()
    return sm.OLS(df["r"], sm.add_constant(df["q"])).fit()


def rolling_kyle_lambda(
    returns: pd.Series,
    signed_volume: pd.Series,
    timestamps: pd.Series,
    window: int = 120,
) -> pd.Series:
    lambdas, times = [], []
    r, q, t = returns.values, signed_volume.values, timestamps.values
    for i in range(window, len(r)):
        y, x = r[i - window : i], q[i - window : i]
        mask = np.isfinite(y) & np.isfinite(x)
        if mask.sum() < window // 2:
            lambdas.append(np.nan)
        else:
            X = np.column_stack([np.ones(mask.sum()), x[mask]])
            lambdas.append(np.linalg.lstsq(X, y[mask], rcond=None)[0][1])
        times.append(t[i])
    return pd.Series(lambdas, index=pd.to_datetime(times, utc=True), name="kyle_lambda")


def classify_regimes(df, stress_q=0.9, normal_q=0.5):
    spread = df["relative_spread"]
    return spread >= spread.quantile(stress_q), spread <= spread.quantile(normal_q)


def run_experiment(df: pd.DataFrame, cfg: dict | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    set_style()
    window = cfg.get("kyle_window", 300)
    max_pts = cfg.get("plot_max_points", 8000)

    t = ensure_timestamp(df)
    full = estimate_kyle_lambda(df["return"], df["signed_trade_volume"])
    roll = rolling_kyle_lambda(
        df["return"], df["signed_trade_volume"], t, window=window
    )
    stress, normal = classify_regimes(
        df, cfg.get("stress_spread_quantile", 0.9), cfg.get("normal_spread_quantile", 0.5)
    )
    stress_ols = estimate_kyle_lambda(
        df.loc[stress, "return"], df.loc[stress, "signed_trade_volume"]
    )
    normal_ols = estimate_kyle_lambda(
        df.loc[normal, "return"], df.loc[normal, "signed_trade_volume"]
    )

    with open(TABLES_DIR / "exp2_kyle_ols.txt", "w") as f:
        for title, model in [
            ("Full sample", full),
            ("Stressed L2 liquidity", stress_ols),
            ("Normal L2 liquidity", normal_ols),
        ]:
            f.write(f"=== {title} ===\n{model.summary().as_text()}\n\n")

    clean = df.dropna(subset=["return", "signed_trade_volume"])
    sub = clean.sample(
        n=min(8000, len(clean)), random_state=cfg.get("random_seed", 42)
    ) if len(clean) > 0 else clean
    q99 = sub["signed_trade_volume"].quantile(0.99)
    sub = sub[sub["signed_trade_volume"].abs() <= q99]

    fig, ax = plt.subplots(figsize=(8, 6))
    hb = ax.hexbin(
        sub["signed_trade_volume"], sub["return"] * 1e4,
        gridsize=45, cmap="YlOrRd", mincnt=1, bins="log",
    )
    plt.colorbar(hb, ax=ax, label="log(count)")
    xline = np.linspace(sub["signed_trade_volume"].quantile(0.01),
                        sub["signed_trade_volume"].quantile(0.99), 100)
    lam = full.params.iloc[-1]
    ax.plot(xline, (full.params["const"] + lam * xline) * 1e4,
            color="black", lw=2.5, label=f"OLS λ = {lam:.2e}")
    ax.set_xlabel("Signed trade volume (BTC)")
    ax.set_ylabel("Return (bps)")
    ax.set_title("Kyle (1985): L2 signed flow proxy vs return")
    ax.legend()
    save_figure("exp2_signed_volume_vs_returns", FIGURES_DIR)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    idx = roll.index if isinstance(roll.index, pd.DatetimeIndex) else pd.to_datetime(roll.index, utc=True)
    step = max(1, len(roll) // max_pts)
    ax.plot(idx[::step], roll.values[::step], color=PALETTE["lambda"], lw=1)
    ax.axhline(full.params.iloc[-1], color="gray", ls="--", label="Full-sample λ")
    med = roll.median()
    ax.axhline(med, color=PALETTE["depth"], ls=":", label=f"Median λ = {med:.2e}")
    ax.set_ylabel("Kyle λ")
    ax.set_title(f"Rolling price impact (window={window} obs)")
    ax.legend()
    format_time_axis(ax)
    save_figure("exp2_rolling_lambda", FIGURES_DIR)

    boot = []
    rng = np.random.default_rng(42)
    r, q = df["return"].dropna().values, df["signed_trade_volume"].dropna().values
    n = min(len(r), 8000)
    for _ in range(300):
        ix = rng.integers(0, len(r), n)
        X = np.column_stack([np.ones(n), q[ix]])
        boot.append(np.linalg.lstsq(X, r[ix], rcond=None)[0][1])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(boot, bins=50, color=PALETTE["lambda"], edgecolor="white", alpha=0.85)
    ax.axvline(lam, color="black", ls="--", lw=2, label=f"Full λ = {lam:.2e}")
    ax.axvline(stress_ols.params.iloc[-1], color=PALETTE["stress"], ls="-",
               label=f"Stress λ = {stress_ols.params.iloc[-1]:.2e}")
    ax.axvline(normal_ols.params.iloc[-1], color=PALETTE["normal"], ls="-",
               label=f"Normal λ = {normal_ols.params.iloc[-1]:.2e}")
    ax.set_xlabel("λ (price impact)")
    ax.set_title("Bootstrap vs regime-specific Kyle λ")
    ax.legend(fontsize=8)
    save_figure("exp2_lambda_histogram", FIGURES_DIR)

    return {
        "full_ols": full,
        "stress_ols": stress_ols,
        "normal_ols": normal_ols,
        "rolling_lambda": roll,
    }
