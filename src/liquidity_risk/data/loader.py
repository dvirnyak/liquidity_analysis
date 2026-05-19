"""Load and clean L2 panels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from liquidity_risk.config import PROCESSED_DIR, load_config
from liquidity_risk.features.lob_features import compute_lob_features


def load_lob_panel(path: Path | None = None) -> pd.DataFrame:
    cfg = load_config()
    symbol = cfg["symbol"]
    if path is None:
        for candidate in (
            PROCESSED_DIR / f"{symbol}_l2_panel.parquet",
            PROCESSED_DIR / f"{symbol}_features.parquet",
        ):
            if candidate.exists():
                path = candidate
                break
    if path is None or not path.exists():
        raise FileNotFoundError(
            "No processed panel. Run: python -m liquidity_risk prepare"
        )
    df = pd.read_parquet(path)
    return clean_lob_data(df)


def clean_lob_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates("timestamp")
    if "mid_price" not in df.columns:
        df["mid_price"] = (df["best_bid"] + df["best_ask"]) / 2
    valid = (df["best_ask"] > df["best_bid"]) & (df["best_bid"] > 0)
    df = df.loc[valid].reset_index(drop=True)
    for col in ("bid_depth_topk", "ask_depth_topk"):
        if col in df.columns:
            df[col] = df[col].clip(lower=0)
    return df


def load_and_process(*, save: bool = True) -> pd.DataFrame:
    cfg = load_config()
    df = load_lob_panel()
    if "spread" not in df.columns:
        df = compute_lob_features(df, cfg)
    if save:
        out = PROCESSED_DIR / f"{cfg['symbol']}_features.parquet"
        df.to_parquet(out, index=False)
    return df.sort_values("timestamp").reset_index(drop=True)
