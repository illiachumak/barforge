"""Synthetic OHLC generation + a generic OHLCV CSV loader.

`make_ohlc` is the single source for synthetic bars (used by examples and tests).
No exchange-specific loaders live here — barforge consumes a plain DataFrame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .resample import resample


def make_ohlc(n: int = 400, seed: int = 0, tf: str = "5min",
              base: float = 100.0, vol: float = 0.5, start: str = "2024-01-01") -> pd.DataFrame:
    """Deterministic OHLC random walk with valid bars and a tz-aware UTC index."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=tf, tz="UTC")
    rets = rng.normal(0, vol, n)
    close = base + np.cumsum(rets)
    open_ = np.empty(n)
    open_[0] = base
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, vol, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, vol, n))
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close,
         "Volume": rng.uniform(1, 10, n)},
        index=idx,
    )
    df.index.name = "open_time"
    return df


def make_1m_5m(n_5m: int = 200, seed: int = 0):
    """A 1m frame and its exact 5m resample. Returns (df_1m, df_5m)."""
    df_1m = make_ohlc(n=n_5m * 5, seed=seed, tf="1min")
    return df_1m, resample(df_1m, "5m")


def load_csv(path: str, tz: str = "UTC") -> pd.DataFrame:
    """Load an OHLCV CSV into the barforge DataFrame contract.

    Finds a time column (named open_time/timestamp/date/time/datetime, else the
    first column), parses it as UTC, and normalizes Open/High/Low/Close/Volume
    column names (case-insensitive). Returns a frame with a tz-aware
    DatetimeIndex named 'open_time' and capitalized OHLCV columns.
    """
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    tcol = None
    for cand in ("open_time", "timestamp", "date", "time", "datetime"):
        if cand in lower:
            tcol = lower[cand]
            break
    if tcol is None:
        tcol = df.columns[0]
    idx = pd.to_datetime(df[tcol], utc=True)
    df = df.drop(columns=[tcol])
    ren = {c: c.lower().capitalize() for c in df.columns
           if c.lower() in ("open", "high", "low", "close", "volume")}
    df = df.rename(columns=ren)
    df.index = pd.DatetimeIndex(idx)
    df.index.name = "open_time"
    keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    return df[keep]
