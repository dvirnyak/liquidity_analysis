"""
Parse L2 (multi-level) order book files into a long-format snapshot table.

Supported layouts (auto-detected):
  - Long: timestamp, side, level, price, quantity
  - JSON: timestamp, bids, asks (list of [price, qty])
  - Wide: bid_price_1, bid_qty_1, ask_price_1, ask_qty_1, ...
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_book_json(val) -> list[list[float]]:
    if isinstance(val, (list, tuple)):
        return [[float(p), float(q)] for p, q in val]
    if not isinstance(val, str):
        return []
    s = val.strip()
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return []
    return [[float(p), float(q)] for p, q in parsed]


def _long_from_json_row(ts, bids, asks) -> list[dict]:
    rows = []
    for side, book in [("bid", bids), ("ask", asks)]:
        for lvl, (price, qty) in enumerate(book):
            rows.append(
                {
                    "timestamp": ts,
                    "side": side,
                    "level": lvl,
                    "price": price,
                    "quantity": qty,
                }
            )
    return rows


def parse_json_lob(df: pd.DataFrame) -> pd.DataFrame:
    """Columns: timestamp + bids + asks (JSON arrays)."""
    bid_col = next((c for c in df.columns if c.lower() in ("bids", "bid", "b")), None)
    ask_col = next((c for c in df.columns if c.lower() in ("asks", "ask", "a")), None)
    ts_col = _timestamp_col(df)
    rows = []
    for _, r in df.iterrows():
        bids = _parse_book_json(r[bid_col])
        asks = _parse_book_json(r[ask_col])
        rows.extend(_long_from_json_row(r[ts_col], bids, asks))
    return pd.DataFrame(rows)


def parse_wide_lob(df: pd.DataFrame) -> pd.DataFrame:
    """Columns bid_price_1, bid_qty_1, ask_price_1, ..."""
    ts_col = _timestamp_col(df)
    bid_p = sorted([c for c in df.columns if re.match(r"bid[_]?p(rice)?[_]?\d+", c, re.I)])
    bid_q = sorted([c for c in df.columns if re.match(r"bid[_]?(qty|quantity|size|vol)[_]?\d+", c, re.I)])
    ask_p = sorted([c for c in df.columns if re.match(r"ask[_]?p(rice)?[_]?\d+", c, re.I)])
    ask_q = sorted([c for c in df.columns if re.match(r"ask[_]?(qty|quantity|size|vol)[_]?\d+", c, re.I)])
    if not bid_p and not ask_p:
        # alternate: b1_price, a1_price
        bid_p = sorted([c for c in df.columns if re.match(r"b\d+[_]?price", c, re.I)])
        bid_q = sorted([c for c in df.columns if re.match(r"b\d+[_]?(qty|quantity|size)", c, re.I)])
        ask_p = sorted([c for c in df.columns if re.match(r"a\d+[_]?price", c, re.I)])
        ask_q = sorted([c for c in df.columns if re.match(r"a\d+[_]?(qty|quantity|size)", c, re.I)])

    rows = []
    for _, r in df.iterrows():
        ts = r[ts_col]
        for lvl, (pc, qc) in enumerate(zip(bid_p, bid_q)):
            rows.append(
                {
                    "timestamp": ts,
                    "side": "bid",
                    "level": lvl,
                    "price": float(r[pc]),
                    "quantity": float(r[qc]),
                }
            )
        for lvl, (pc, qc) in enumerate(zip(ask_p, ask_q)):
            rows.append(
                {
                    "timestamp": ts,
                    "side": "ask",
                    "level": lvl,
                    "price": float(r[pc]),
                    "quantity": float(r[qc]),
                }
            )
    return pd.DataFrame(rows)


def parse_long_lob(df: pd.DataFrame) -> pd.DataFrame:
    ts_col = _timestamp_col(df)
    side_col = next(c for c in df.columns if c.lower() in ("side", "s"))
    lvl_col = next((c for c in df.columns if c.lower() in ("level", "lvl", "depth_level")), None)
    price_col = next(c for c in df.columns if "price" in c.lower())
    qty_col = next(c for c in df.columns if any(x in c.lower() for x in ("qty", "quantity", "size", "vol")))
    out = df[[ts_col, side_col, price_col, qty_col]].copy()
    out.columns = ["timestamp", "side", "price", "quantity"]
    if lvl_col:
        out["level"] = df[lvl_col]
    else:
        out["level"] = 0
    out["side"] = out["side"].str.lower().replace({"buy": "bid", "sell": "ask", "b": "bid", "a": "ask"})
    return out


def _timestamp_col(df: pd.DataFrame) -> str:
    for name in ("timestamp", "ts", "time", "datetime", "date"):
        if name in df.columns:
            return name
    raise ValueError(f"No timestamp column in {list(df.columns)}")


def detect_and_parse(df: pd.DataFrame) -> pd.DataFrame:
    cols_lower = {c.lower() for c in df.columns}
    if "bids" in cols_lower or "asks" in cols_lower:
        return parse_json_lob(df)
    if any(re.match(r"bid.*\d", c, re.I) for c in df.columns):
        return parse_wide_lob(df)
    if "side" in cols_lower and any("price" in c for c in cols_lower):
        return parse_long_lob(df)
    raise ValueError(f"Unrecognized L2 format: {list(df.columns)[:20]}")


def read_l2_file(path: Path, nrows: int | None = None) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix in (".csv", ".gz"):
        df = pd.read_csv(path, nrows=nrows)
    else:
        raise ValueError(f"Unsupported file type: {path}")
    return detect_and_parse(df)


def l2_long_to_panel(
    long_df: pd.DataFrame,
    top_k: int = 5,
    max_levels: int | None = None,
) -> pd.DataFrame:
    """
    Aggregate L2 long snapshots to per-timestamp panel (L1 quotes + L2 depth).

    Uses all levels up to max_levels for depth; best bid/ask from level 0.
    """
    df = long_df.copy()
    ts = df["timestamp"]
    if pd.api.types.is_numeric_dtype(ts):
        # Kaggle fast42: millisecond epoch (e.g. 1754994070014)
        unit = "ms" if ts.max() > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(ts, unit=unit, utc=True)
    else:
        df["timestamp"] = pd.to_datetime(ts, utc=True)
    df = df.sort_values(["timestamp", "side", "level"])

    if max_levels is not None:
        # fast42 levels are 1-indexed (1 = touch)
        df = df[df["level"] <= max_levels]

    panels = []
    for ts, grp in df.groupby("timestamp", sort=True):
        bids = grp[grp["side"] == "bid"].sort_values("level")
        asks = grp[grp["side"] == "ask"].sort_values("level")
        if bids.empty or asks.empty:
            continue

        touch_bid = bids.nsmallest(1, "level")
        touch_ask = asks.nsmallest(1, "level")
        best_bid = float(touch_bid["price"].max())
        best_ask = float(touch_ask["price"].min())
        bid_depth = float(bids.nsmallest(top_k, "level")["quantity"].sum())
        ask_depth = float(asks.nsmallest(top_k, "level")["quantity"].sum())
        bid_depth_all = float(bids["quantity"].sum())
        ask_depth_all = float(asks["quantity"].sum())

        panels.append(
            {
                "timestamp": ts,
                "best_bid": best_bid,
                "best_ask": best_ask,
                "mid_price": (best_bid + best_ask) / 2,
                "bid_depth_topk": bid_depth,
                "ask_depth_topk": ask_depth,
                "bid_depth_l2": bid_depth_all,
                "ask_depth_l2": ask_depth_all,
                "n_bid_levels": len(bids),
                "n_ask_levels": len(asks),
            }
        )

    return pd.DataFrame(panels)
