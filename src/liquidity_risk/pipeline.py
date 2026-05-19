"""End-to-end research pipeline."""

from __future__ import annotations

from typing import Any

import pandas as pd

from liquidity_risk.config import load_config
from liquidity_risk.data.download import prepare_dataset
from liquidity_risk.data.loader import load_and_process
from liquidity_risk.experiments.execution import run_experiment as run_execution
from liquidity_risk.experiments.kyle_lambda import run_experiment as run_kyle
from liquidity_risk.experiments.liquidity_volatility import run_experiment as run_liquidity_vol
from liquidity_risk.plotting.hypothesis_figures import plot_all_hypotheses
from liquidity_risk.risk.var_metrics import run_experiment as run_var


def load_panel(*, rebuild: bool = False) -> pd.DataFrame:
    if rebuild:
        prepare_dataset()
    try:
        return load_and_process(save=True)
    except FileNotFoundError:
        prepare_dataset()
        return load_and_process(save=True)


def run_experiments(
    df: pd.DataFrame | None = None,
    cfg: dict[str, Any] | None = None,
    *,
    include_var: bool = True,
    include_figures: bool = True,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    df = df if df is not None else load_panel()

    results: dict[str, Any] = {
        "panel_rows": len(df),
        "h1": run_liquidity_vol(df, cfg),
        "h2": run_kyle(df, cfg),
        "h3": run_execution(df, cfg),
    }
    if include_var:
        results["var"] = run_var(df, cfg)
    if include_figures:
        plot_all_hypotheses(df, cfg)
    return results
