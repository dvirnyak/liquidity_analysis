"""
Experiment 3: Portfolio liquidation — execution strategies.

Strategies: immediate, TWAP, VWAP, simplified Almgren-Chriss.
Metrics: cost, slippage, implementation shortfall, execution variance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from liquidity_risk.config import FIGURES_DIR, TABLES_DIR, load_config
from liquidity_risk.plotting.style import PALETTE, save_figure, set_style
from liquidity_risk.plotting.timeseries import format_time_axis


@dataclass
class ExecutionResult:
    strategy: str
    regime: str
    total_cost: float
    slippage: float
    implementation_shortfall: float
    execution_variance: float
    trajectory: np.ndarray
    cumulative_cost: np.ndarray
    timestamps: np.ndarray | None = None


def _impact_price(
    mid: float,
    spread: float,
    depth: float,
    qty: float,
    lambda_impact: float = 1e-4,
    side: str = "sell",
) -> float:
    """Effective execution price: sell hits bid (below mid), buy lifts ask."""
    half_spread = spread / 2
    depth = max(depth, 1e-6)
    impact = lambda_impact * (qty / depth) * mid
    if side == "sell":
        return mid - half_spread - impact
    return mid + half_spread + impact


def simulate_immediate(
    mid: np.ndarray,
    spread: np.ndarray,
    depth: np.ndarray,
    Q: float,
    lambda_impact: float,
) -> ExecutionResult:
    """Sell entire position at t=0."""
    p0 = mid[0]
    eff = _impact_price(mid[0], spread[0], depth[0], Q, lambda_impact)
    cost = Q * (p0 - eff)
    traj = np.full(len(mid), Q)
    cum = np.full(len(mid), cost)
    return ExecutionResult(
        "immediate",
        "",
        cost,
        cost / Q,
        cost,
        0.0,
        traj,
        cum,
    )


def simulate_twap(
    mid: np.ndarray,
    spread: np.ndarray,
    depth: np.ndarray,
    Q: float,
    n_slices: int,
    lambda_impact: float,
) -> ExecutionResult:
    q_slice = Q / n_slices
    costs = []
    remaining = Q
    traj = []
    for t in range(min(n_slices, len(mid))):
        eff = _impact_price(mid[t], spread[t], depth[t], q_slice, lambda_impact)
        c = q_slice * (mid[t] - eff)
        costs.append(c)
        remaining -= q_slice
        traj.append(remaining)
    total = sum(costs)
    is_shortfall = total - Q * (mid[0] - mid[min(n_slices, len(mid)) - 1])
    return ExecutionResult(
        "TWAP",
        "",
        total,
        total / Q,
        is_shortfall,
        np.var(costs) if costs else 0.0,
        np.array(traj),
        np.cumsum(costs),
    )


def simulate_vwap(
    mid: np.ndarray,
    spread: np.ndarray,
    depth: np.ndarray,
    volume: np.ndarray,
    Q: float,
    n_slices: int,
    lambda_impact: float,
) -> ExecutionResult:
    """Allocate slices proportional to market volume."""
    vol = volume[:n_slices].clip(min=1e-8)
    weights = vol / vol.sum()
    costs = []
    traj = []
    remaining = Q
    for t, w in enumerate(weights):
        q = Q * w
        eff = _impact_price(mid[t], spread[t], depth[t], q, lambda_impact)
        c = q * (mid[t] - eff)
        costs.append(c)
        remaining -= q
        traj.append(remaining)
    total = sum(costs)
    return ExecutionResult(
        "VWAP",
        "",
        total,
        total / Q,
        total,
        np.var(costs) if costs else 0.0,
        np.array(traj),
        np.cumsum(costs),
    )


def simulate_almgren_chriss(
    mid: np.ndarray,
    spread: np.ndarray,
    depth: np.ndarray,
    Q: float,
    n_slices: int,
    sigma: float,
    gamma: float = 0.1,
    lambda_impact: float = 1e-4,
) -> ExecutionResult:
    """
    Simplified Almgren-Chriss: front-loaded execution when risk aversion is high.

    x_j = Q * sinh(kappa * (T - t_j)) / sinh(kappa * T),  kappa ~ sqrt(gamma * sigma^2 / eta).
    """
    T = n_slices
    eta = lambda_impact
    kappa = np.sqrt(max(gamma * sigma**2 / max(eta, 1e-12), 1e-8))
    times = np.arange(1, T + 1)
    if kappa * T > 20:
        shares = np.linspace(Q / T, Q / T, T)  # numerical fallback
    else:
        remaining_frac = np.sinh(kappa * (T - times)) / np.sinh(kappa * T)
        shares = Q * (-np.diff(np.concatenate([[1.0], remaining_frac])))
        shares = np.clip(shares, 0, Q)

    costs = []
    traj = []
    rem = Q
    for t in range(T):
        q = shares[t] if t < len(shares) else 0
        eff = _impact_price(mid[t], spread[t], depth[t], q, lambda_impact)
        c = q * (mid[t] - eff)
        costs.append(c)
        rem -= q
        traj.append(rem)
    total = sum(costs)
    return ExecutionResult(
        "Almgren-Chriss",
        "",
        total,
        total / Q,
        total,
        np.var(costs) if costs else 0.0,
        np.array(traj),
        np.cumsum(costs),
    )


def _attach_times(results: list[ExecutionResult], times: np.ndarray) -> list[ExecutionResult]:
    for r in results:
        r.timestamps = times
    return results


def run_strategies_on_slice(
    df: pd.DataFrame,
    start: int,
    n_slices: int,
    Q: float,
    lambda_impact: float,
    sigma: float,
    gamma: float = 0.1,
) -> list[ExecutionResult]:
    sl = df.iloc[start : start + n_slices]
    mid = sl["mid_price"].values
    spread = sl["spread"].values
    depth = sl["total_depth_topk"].values
    vol = sl["volume"].values if "volume" in sl.columns else np.ones(n_slices)
    times = pd.to_datetime(sl["timestamp"], utc=True).values

    results = [
        simulate_immediate(mid, spread, depth, Q, lambda_impact),
        simulate_twap(mid, spread, depth, Q, n_slices, lambda_impact),
        simulate_vwap(mid, spread, depth, vol, Q, n_slices, lambda_impact),
        simulate_almgren_chriss(
            mid, spread, depth, Q, n_slices, sigma,
            gamma=gamma, lambda_impact=lambda_impact,
        ),
    ]
    return _attach_times(results, times)


def run_experiment(df: pd.DataFrame, cfg: dict | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    set_style()

    Q = cfg.get("portfolio_size", 10.0)
    n_slices = cfg.get("execution_slices", 20)
    lambda_impact = cfg.get("impact_lambda", 2e-4)
    gamma = cfg.get("almgren_gamma", 0.1)
    sigma = df["return"].std()

    stress = df["relative_spread"] >= df["relative_spread"].quantile(
        cfg.get("stress_spread_quantile", 0.9)
    )
    normal = df["relative_spread"] <= df["relative_spread"].quantile(
        cfg.get("normal_spread_quantile", 0.5)
    )

    records = []
    cum_paths = {"normal": {}, "stress": {}}

    for regime_name, mask in [("normal", normal), ("stress", stress)]:
        indices = np.where(mask.values)[0]
        if len(indices) < n_slices + 10:
            continue
        starts = indices[:: max(1, len(indices) // 30)][:30]
        for start in starts:
            results = run_strategies_on_slice(
                df, int(start), n_slices, Q, lambda_impact, sigma, gamma
            )
            for res in results:
                res.regime = regime_name
                records.append(
                    {
                        "strategy": res.strategy,
                        "regime": regime_name,
                        "total_cost": res.total_cost,
                        "slippage": res.slippage,
                        "implementation_shortfall": res.implementation_shortfall,
                        "execution_variance": res.execution_variance,
                    }
                )
                if res.strategy not in cum_paths[regime_name]:
                    cum_paths[regime_name][res.strategy] = res.cumulative_cost

    summary = pd.DataFrame(records)
    summary.to_csv(TABLES_DIR / "exp3_execution_summary.csv", index=False)

    time_paths: dict[str, dict[str, tuple]] = {"normal": {}, "stress": {}}

    for regime_name, mask in [("normal", normal), ("stress", stress)]:
        indices = np.where(mask.values)[0]
        if len(indices) < n_slices + 10:
            continue
        start0 = int(indices[len(indices) // 2])
        for res in run_strategies_on_slice(
            df, start0, n_slices, Q, lambda_impact, sigma, gamma
        ):
            if res.timestamps is not None and len(res.cumulative_cost) > 1:
                tt = res.timestamps[: len(res.cumulative_cost)]
                time_paths[regime_name][res.strategy] = (tt, res.cumulative_cost)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    styles = {
        "immediate": {"color": PALETTE["stress"], "lw": 2},
        "TWAP": {"color": PALETTE["normal"], "lw": 1.5},
        "VWAP": {"color": PALETTE["depth"], "lw": 1.5},
        "Almgren-Chriss": {"color": PALETTE["lambda"], "lw": 1.5},
    }
    for ax, regime in zip(axes, ["normal", "stress"]):
        for strat, (tt, cum) in time_paths.get(regime, {}).items():
            st = styles.get(strat, {})
            ax.plot(tt, cum, label=strat, **st)
        ax.set_title(f"Cumulative liquidation cost — {regime} L2 regime")
        ax.set_ylabel("Cost (USD)")
        ax.legend(fontsize=8)
        format_time_axis(ax)
    save_figure("exp3_cumulative_cost", FIGURES_DIR)

    agg = summary.groupby(["strategy", "regime"]).agg(
        mean_cost=("total_cost", "mean"),
        mean_slippage=("slippage", "mean"),
        mean_var=("execution_variance", "mean"),
        std_cost=("total_cost", "std"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    strategies = agg["strategy"].unique()
    x = np.arange(len(strategies))
    w = 0.35
    for i, regime in enumerate(["normal", "stress"]):
        sub = agg[agg["regime"] == regime].set_index("strategy").reindex(strategies)
        color = PALETTE["normal"] if regime == "normal" else PALETTE["stress"]
        ax.bar(
            x + (i - 0.5) * w,
            sub["mean_cost"],
            w,
            yerr=sub["std_cost"].fillna(0),
            label=f"{regime} (L2 spread regime)",
            color=color,
            alpha=0.85,
            capsize=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, rotation=15, ha="right")
    ax.set_ylabel("Mean total cost (USD)")
    ax.set_title("Execution strategy comparison (L2 liquidity regimes)")
    ax.legend()
    save_figure("exp3_strategy_comparison", FIGURES_DIR)

    fig, ax = plt.subplots(figsize=(8, 5))
    pivot = agg.pivot(index="strategy", columns="regime", values="mean_cost")
    pivot.plot(kind="barh", ax=ax, color=[PALETTE["normal"], PALETTE["stress"]])
    ax.set_xlabel("Mean cost (USD)")
    ax.set_title("Cost by strategy: normal vs stressed L2")
    ax.legend(title="Regime")
    save_figure("exp3_execution_trajectories", FIGURES_DIR)

    return {"summary": summary, "aggregate": agg}
