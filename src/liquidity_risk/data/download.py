"""
Build research dataset from Kaggle L2 order book only (no Binance aggTrades).

Signed flow for Kyle λ is inferred from L2 depth changes (quote-flow proxy).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from liquidity_risk.config import PROCESSED_DIR, RAW_DIR, load_config
from liquidity_risk.data.kaggle_l2 import load_kaggle_l2_panel


def infer_signed_flow_from_l2(panel: pd.DataFrame) -> pd.DataFrame:
    """
    L2-only signed flow proxy.

    Net change in bid vs ask depth at top-k levels:
      positive => bid-side liquidity added (buying pressure)
    """
    out = panel.copy()
    d_bid = out["bid_depth_topk"].diff()
    d_ask = out["ask_depth_topk"].diff()
    out["signed_volume"] = d_bid - d_ask
    out["volume"] = d_bid.abs() + d_ask.abs()
    out["return"] = out["mid_price"].pct_change()
    return out


def prepare_dataset(symbol: str | None = None) -> pd.DataFrame:
    """Load L2 from archive/Kaggle, infer signed flow, persist panel."""
    cfg = load_config()
    symbol = symbol or cfg["symbol"]

    print(f"Loading L2: {cfg['kaggle_dataset_title']}")
    print(f"  archive: {cfg.get('archive_zip', 'archive.zip')}")
    lob = load_kaggle_l2_panel(cfg)
    panel = infer_signed_flow_from_l2(lob)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{symbol}_l2_panel.parquet"
    panel.to_parquet(out, index=False)

    (RAW_DIR / "dataset_source.txt").write_text(
        f"L2: Kaggle {cfg['kaggle_dataset']}\n"
        f"Snapshots: {len(panel)}\n"
        f"Range: {panel['timestamp'].min()} — {panel['timestamp'].max()}\n"
        f"Signed flow: L2 depth-change proxy (no aggTrades)\n"
    )
    print(f"Saved {len(panel)} L2 snapshots → {out}")
    return panel
