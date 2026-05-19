"""
Limit order book feature engineering.

Financial intuition:
  - Spread & relative spread: immediate cost of liquidity (Glosten-Harris).
  - Depth: available liquidity at touch; thinner books imply higher impact.
  - Imbalance: order flow pressure; positive imbalance favors upward moves.
  - Realized vol: ex-post risk; used to test liquidity-volatility linkage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_spread(best_bid: pd.Series, best_ask: pd.Series) -> pd.Series:
    return best_ask - best_bid


def compute_relative_spread(best_bid: pd.Series, best_ask: pd.Series) -> pd.Series:
    mid = (best_bid + best_ask) / 2
    return (best_ask - best_bid) / mid


def compute_imbalance(bid_vol: pd.Series, ask_vol: pd.Series) -> pd.Series:
    denom = bid_vol + ask_vol
    return (bid_vol - ask_vol) / denom.replace(0, np.nan)


def compute_top_k_depth(
    bid_vol: pd.Series, ask_vol: pd.Series, k: int = 5
) -> pd.DataFrame:
    """Cumulative top-k depth (here: pre-aggregated top-k volumes)."""
    return pd.DataFrame(
        {
            "bid_depth_topk": bid_vol,
            "ask_depth_topk": ask_vol,
            "total_depth_topk": bid_vol + ask_vol,
        }
    )


def compute_realized_volatility(
    returns: pd.Series, window: int = 60, annualize: bool = False
) -> pd.Series:
    """Rolling std of returns (realized volatility proxy)."""
    rv = returns.rolling(window, min_periods=max(5, window // 5)).std()
    if annualize:
        periods_per_year = 365 * 24 * 60  # minute bars
        rv = rv * np.sqrt(periods_per_year)
    return rv


def compute_signed_trade_volume(
    signed_volume: pd.Series | None,
    returns: pd.Series | None = None,
    volume: pd.Series | None = None,
) -> pd.Series:
    """
    Signed volume: positive for buyer-initiated flow.
    If only volume available, sign from return (Lee-Ready style proxy).
    """
    if signed_volume is not None:
        return signed_volume
    if volume is not None and returns is not None:
        sign = np.sign(returns).replace(0, np.nan).ffill().fillna(0)
        return volume * sign
    raise ValueError("Need signed_volume or (volume, returns)")


def compute_lob_features(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Full feature pipeline on cleaned LOB panel."""
    cfg = cfg or {}
    k = cfg.get("top_k_depth", 5)
    vol_window = cfg.get("rolling_window", 60)
    horizon = cfg.get("volatility_horizon", 10)

    out = df.copy()
    out["spread"] = compute_spread(out["best_bid"], out["best_ask"])
    out["relative_spread"] = compute_relative_spread(out["best_bid"], out["best_ask"])

    # L2 depth: top-k cumulative qty; full L2 depth stored separately
    bid_v = out.get("bid_depth_topk", out.get("bid_volume_topk"))
    ask_v = out.get("ask_depth_topk", out.get("ask_volume_topk"))
    if bid_v is None or ask_v is None:
        bid_v = pd.Series(1.0, index=out.index)
        ask_v = pd.Series(1.0, index=out.index)

    if "bid_depth_topk" not in out.columns or "ask_depth_topk" not in out.columns:
        depth = compute_top_k_depth(bid_v, ask_v, k=k)
        out = out.drop(columns=[c for c in depth.columns if c in out.columns], errors="ignore")
        out = pd.concat([out, depth], axis=1)
    if "total_depth_topk" not in out.columns:
        out["total_depth_topk"] = out["bid_depth_topk"] + out["ask_depth_topk"]
    out["imbalance"] = compute_imbalance(out["bid_depth_topk"], out["ask_depth_topk"])

    if "return" not in out.columns:
        out["return"] = out["mid_price"].pct_change()

    out["realized_volatility"] = compute_realized_volatility(
        out["return"], window=vol_window
    )
    out["future_volatility"] = (
        out["return"].shift(-1).rolling(horizon).std().shift(-horizon + 1)
    )

    sv = out.get("signed_volume")
    vol = out.get("volume")
    if sv is not None and not sv.isna().all():
        out["signed_trade_volume"] = sv
    else:
        out["signed_trade_volume"] = compute_signed_trade_volume(
            None, out["return"], vol
        )

    return out
