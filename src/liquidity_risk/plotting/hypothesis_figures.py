"""
Presentation figures for H1–H3 (Russian labels, publication style).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from liquidity_risk.config import FIGURES_DIR, load_config
from liquidity_risk.experiments.execution import run_experiment as run_execution
from liquidity_risk.experiments.kyle_lambda import (
    classify_regimes,
    estimate_kyle_lambda,
    rolling_kyle_lambda,
)
from liquidity_risk.experiments.liquidity_volatility import (
    lagged_volatility_regression,
    rolling_correlations,
)
from liquidity_risk.plotting.style import PALETTE, save_figure, set_style
from liquidity_risk.plotting.timeseries import (
    downsample_for_plot,
    ensure_timestamp,
    format_time_axis,
)

PRESENTATION_DIR = FIGURES_DIR / "presentation"


def _save(name: str) -> None:
    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    path = PRESENTATION_DIR / f"{name}.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def _banner(fig, hypothesis: str, title: str) -> None:
    fig.suptitle(f"{hypothesis}  |  {title}", fontsize=14, fontweight="bold", y=1.02)


def plot_h1(df: pd.DataFrame, cfg: dict) -> None:
    """H1: ухудшение ликвидности → рост волатильности."""
    set_style()
    window = min(cfg.get("rolling_window", 60), len(df) // 5)
    tdf = df.copy()
    tdf["_t"] = ensure_timestamp(tdf)
    tdf = tdf.sort_values("_t")

    # --- 1. Глубина L2 vs будущая волатильность (lag scatter) ---
    reg = tdf.dropna(subset=["future_volatility", "total_depth_topk"]).copy()
    reg["log_depth"] = np.log(reg["total_depth_topk"].clip(lower=1e-8))
    reg["depth_lag"] = reg["log_depth"].shift(1)
    reg = reg.dropna(subset=["depth_lag", "future_volatility"])

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(
        reg["depth_lag"],
        reg["future_volatility"] * 1e4,
        c=reg["relative_spread"] * 1e4,
        cmap="coolwarm",
        alpha=0.65,
        s=35,
        edgecolors="white",
        linewidths=0.3,
    )
    plt.colorbar(sc, ax=ax, label="Спред (bps)")
    z = np.polyfit(reg["depth_lag"], reg["future_volatility"] * 1e4, 1)
    xl = np.linspace(reg["depth_lag"].min(), reg["depth_lag"].max(), 100)
    ax.plot(xl, np.poly1d(z)(xl), "k--", lw=2, label="Линейный тренд")
    ols = lagged_volatility_regression(df)
    b_depth = ols.params.get("log_depth", ols.params.iloc[2])
    p_depth = ols.pvalues.get("log_depth", ols.pvalues.iloc[2])
    ax.text(
        0.05, 0.95,
        f"β(log depth) = {b_depth:.4f}\np = {p_depth:.4f}",
        transform=ax.transAxes,
        va="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )
    ax.set_xlabel("log(глубина L2 top-k) в момент t−1")
    ax.set_ylabel("Будущая реализ. волатильность (bps)")
    ax.legend(loc="upper right")
    _banner(fig, "H1", "Меньшая глубина стакана → выше будущая волатильность")
    _save("H1_depth_vs_future_volatility")

    # --- 2. Временной ряд: спред и волатильность ---
    sub = downsample_for_plot(tdf.dropna(subset=["realized_volatility"]), max_points=800)
    fig, ax1 = plt.subplots(figsize=(13, 5))
    ax2 = ax1.twinx()
    l1 = ax1.plot(sub["_t"], sub["realized_volatility"] * 1e4, color=PALETTE["vol"],
                  lw=1.2, label="Реализ. волатильность")
    l2 = ax2.plot(sub["_t"], sub["relative_spread"] * 1e4, color=PALETTE["spread"],
                  lw=1, alpha=0.8, label="Относительный спред")
    ax1.set_ylabel("Волатильность (bps)", color=PALETTE["vol"])
    ax2.set_ylabel("Спред (bps)", color=PALETTE["spread"])
    ax1.set_xlabel("Время (UTC)")
    lines = l1 + l2
    ax1.legend(lines, [x.get_label() for x in lines], loc="upper left")
    format_time_axis(ax1)
    _banner(fig, "H1", "Динамика ликвидности и волатильности во времени")
    _save("H1_spread_and_volatility_timeseries")

    # --- 3. Пики волатильности + спред ---
    thresh = tdf["realized_volatility"].quantile(0.95)
    spikes = tdf["realized_volatility"] >= thresh
    sub2 = downsample_for_plot(tdf, max_points=800)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.fill_between(
        sub2["_t"], 0, sub2["relative_spread"] * 1e4,
        color=PALETTE["spread"], alpha=0.25, label="Спред (заливка)",
    )
    ax.plot(sub2["_t"], sub2["realized_volatility"] * 1e4, color=PALETTE["vol"],
            lw=1.3, label="Волатильность")
    ax.scatter(
        tdf.loc[spikes, "_t"],
        tdf.loc[spikes, "realized_volatility"] * 1e4,
        s=45, c=PALETTE["stress"], edgecolors="white", zorder=5,
        label="Пики vol (≥95%)",
    )
    ax.set_ylabel("bps")
    ax.set_xlabel("Время (UTC)")
    ax.legend(loc="upper left")
    format_time_axis(ax)
    _banner(fig, "H1", "Всплески волатильности на фоне ликвидности")
    _save("H1_volatility_spikes")

    # --- 4. Скользящие корреляции ---
    rc = rolling_correlations(df, window=window).dropna()
    if len(rc) > 10:
        fig, ax = plt.subplots(figsize=(13, 4.5))
        tt = pd.to_datetime(rc["timestamp"], utc=True)
        ax.plot(tt, rc["corr_depth_vol"], color=PALETTE["depth"], lw=1.5,
                label="(−Глубина) ↔ Vol: тонкий стакан → высокая vol")
        ax.plot(tt, rc["corr_spread_vol"], color=PALETTE["spread"], lw=1.2,
                label="Спред ↔ Vol")
        ax.axhline(0, color="gray", ls="--")
        ax.set_ylim(-1, 1)
        ax.set_ylabel("Корреляция")
        ax.legend(loc="best", fontsize=9)
        format_time_axis(ax)
        _banner(fig, "H1", f"Скользящая корреляция (окно = {window})")
        _save("H1_rolling_correlations")


def plot_h2(df: pd.DataFrame, cfg: dict) -> None:
    """H2: price impact (Kyle λ) выше в стрессовом режиме."""
    set_style()
    t = ensure_timestamp(df)
    stress, normal = classify_regimes(
        df, cfg.get("stress_spread_quantile", 0.9), cfg.get("normal_spread_quantile", 0.5)
    )
    full = estimate_kyle_lambda(df["return"], df["signed_trade_volume"])
    s_ols = estimate_kyle_lambda(df.loc[stress, "return"], df.loc[stress, "signed_trade_volume"])
    n_ols = estimate_kyle_lambda(df.loc[normal, "return"], df.loc[normal, "signed_trade_volume"])

    lam_full = full.params.iloc[-1]
    lam_stress = s_ols.params.iloc[-1]
    lam_normal = n_ols.params.iloc[-1]

    # --- 1. Главный слайд: λ по режимам ---
    fig, ax = plt.subplots(figsize=(8, 5.5))
    labels = ["Нормальный\nрежим", "Полная\nвыборка", "Стрессовый\nрежим"]
    values = [abs(lam_normal), abs(lam_full), abs(lam_stress)]
    colors = [PALETTE["normal"], "gray", PALETTE["stress"]]
    bars = ax.bar(labels, values, color=colors, edgecolor="white", width=0.55)
    for bar, v, raw in zip(bars, values, [lam_normal, lam_full, lam_stress]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{raw:.2e}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("|Kyle λ|  (|d(return)/d(flow)|)")
    ax.set_title("")
    n_s, n_n = stress.sum(), normal.sum()
    ax.text(
        0.5, 0.98,
        f"n: норм. = {n_n}, стресс = {n_s}",
        transform=ax.transAxes, ha="center", va="top", fontsize=10,
    )
    _banner(fig, "H2", "Price impact выше при стрессовой ликвидности L2")
    _save("H2_lambda_by_regime")

    # --- 2. Hexbin + регрессии ---
    clean = df.dropna(subset=["return", "signed_trade_volume"])
    sub = clean.sample(n=min(500, len(clean)), random_state=42) if len(clean) else clean
    fig, ax = plt.subplots(figsize=(8, 6))
    hb = ax.hexbin(
        sub["signed_trade_volume"], sub["return"] * 1e4,
        gridsize=35, cmap="YlOrRd", mincnt=1, bins="log",
    )
    plt.colorbar(hb, ax=ax, label="log(число наблюдений)")
    xline = np.linspace(sub["signed_trade_volume"].quantile(0.05),
                        sub["signed_trade_volume"].quantile(0.95), 50)
    ax.plot(xline, (full.params["const"] + lam_full * xline) * 1e4,
            "k-", lw=2, label=f"OLS: λ = {lam_full:.2e}")
    ax.set_xlabel("Подписанный поток L2 (Δbid depth − Δask depth)")
    ax.set_ylabel("Доходность (bps)")
    ax.legend()
    _banner(fig, "H2", "Kyle (1985):  r = α + λ·q")
    _save("H2_flow_vs_returns")

    # --- 3. Rolling λ ---
    window = min(cfg.get("kyle_window", 120), len(df) // 4)
    roll = rolling_kyle_lambda(df["return"], df["signed_trade_volume"], t, window=window)
    if roll.notna().sum() > 5:
        fig, ax = plt.subplots(figsize=(13, 4.5))
        ax.plot(roll.index, roll.abs(), color=PALETTE["lambda"], lw=1.2)
        ax.axhline(abs(lam_stress), color=PALETTE["stress"], ls="--",
                   label=f"|λ| стресс = {abs(lam_stress):.2e}")
        ax.axhline(abs(lam_normal), color=PALETTE["normal"], ls=":",
                   label=f"|λ| норм. = {abs(lam_normal):.2e}")
        ax.set_ylabel("|Kyle λ|")
        ax.legend()
        format_time_axis(ax)
        _banner(fig, "H2", "Динамика price impact во времени")
        _save("H2_rolling_lambda")


def plot_h3(df: pd.DataFrame, cfg: dict) -> None:
    """H3: оптимальное исполнение снижает стоимость ликвидации."""
    run_execution(df, cfg)  # refreshes standard exp3 plots

    import pandas as pd
    from liquidity_risk.config import TABLES_DIR

    agg = pd.read_csv(TABLES_DIR / "exp3_execution_summary.csv")
    summary = agg.groupby(["strategy", "regime"])["total_cost"].mean().reset_index()

    # --- 1. Главный слайд: сравнение стратегий ---
    set_style()
    pivot = summary.pivot(index="strategy", columns="regime", values="total_cost")
    order = ["TWAP", "Almgren-Chriss", "VWAP", "immediate"]
    pivot = pivot.reindex([s for s in order if s in pivot.index])

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(pivot))
    w = 0.35
    if "normal" in pivot.columns:
        ax.bar(x - w / 2, pivot["normal"], w, label="Нормальная ликвидность",
               color=PALETTE["normal"], edgecolor="white")
    if "stress" in pivot.columns:
        ax.bar(x + w / 2, pivot["stress"], w, label="Стрессовая ликвидность",
               color=PALETTE["stress"], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, fontsize=11)
    ax.set_ylabel("Средняя стоимость ликвидации (USD)")
    ax.legend()
    if "normal" in pivot.columns and "immediate" in pivot.index:
        imm = pivot.loc["immediate", "normal"]
        twap = pivot.loc["TWAP", "normal"] if "TWAP" in pivot.index else np.nan
        if twap > 0:
            ax.text(0.02, 0.98, f"TWAP vs Immediate: −{(1 - twap/imm)*100:.0f}%",
                    transform=ax.transAxes, va="top",
                    bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.8))
    _banner(fig, "H3", "Оптимальное исполнение дешевле немедленной продажи")
    _save("H3_strategy_cost_comparison")

    # --- 2. Относительная стоимость (index immediate = 100) ---
    fig, ax = plt.subplots(figsize=(9, 5))
    base = pivot["normal"] if "normal" in pivot.columns else pivot.iloc[:, 0]
    rel = (base / base.get("immediate", base.max())) * 100
    colors_bar = [PALETTE["depth"] if s not in ("immediate",) else PALETTE["stress"]
                  for s in rel.index]
    ax.barh(rel.index, rel.values, color=colors_bar, edgecolor="white")
    ax.axvline(100, color="gray", ls="--", label="Immediate = 100%")
    ax.set_xlabel("Стоимость относительно Immediate (%)")
    ax.invert_yaxis()
    ax.legend()
    _banner(fig, "H3", "Индекс стоимости (Immediate = 100%)")
    _save("H3_relative_cost_index")


def plot_all_hypotheses(df: pd.DataFrame, cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    plot_h1(df, cfg)
    plot_h2(df, cfg)
    plot_h3(df, cfg)
