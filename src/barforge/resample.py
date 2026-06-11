"""Generic OHLCV resampling (timeframe up-aggregation).

label/closed='left': a bar is stamped by its OPEN time and covers
[open, open+tf). This is the convention the MTF alignment relies on.
"""
from __future__ import annotations

import pandas as pd

_OHLC_AGG = {
    "Open": "first", "High": "max", "Low": "min", "Close": "last",
    "Volume": "sum", "QuoteVolume": "sum", "Trades": "sum",
    "TakerBuyVolume": "sum", "TakerBuyQuoteVolume": "sum",
}


def _rule(tf: str) -> str:
    """Map a short timeframe code to a pandas offset alias. 'm'->'min',
    'd'->'D', 'h' stays 'h' (pandas >=2.2 uses lowercase hourly)."""
    if not tf:
        return tf
    last = tf[-1]
    if last == "m":
        return tf[:-1] + "min"
    if last == "d":
        return tf[:-1] + "D"
    return tf  # 'h' and explicit pandas aliases pass through


def resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Up-aggregate OHLCV to ``tf`` (e.g. '30m', '1h', '4h', '1d').

    Open=first, High=max, Low=min, Close=last; volume-like columns summed.
    Drops empty bars. Index is stamped by OPEN time.
    """
    agg = {k: v for k, v in _OHLC_AGG.items() if k in df.columns}
    out = df.resample(_rule(tf), label="left", closed="left").agg(agg)
    out = out.dropna(subset=["Open"])
    if "Trades" in out.columns:
        out["Trades"] = out["Trades"].astype("int64")
    out.index.name = df.index.name or "open_time"
    return out
