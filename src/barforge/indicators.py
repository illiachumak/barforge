"""Causal indicators for barforge strategies (thin pandas wrappers, no ta-lib).

Every indicator here is causal: the value at index t depends only on data at
indices <= t, so it is safe to read inside a strategy's decision for bar t.
"""
from __future__ import annotations

import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average (adjust=False recursion). Causal."""
    return series.ewm(span=span, adjust=False).mean()


def sma(series: pd.Series, n: int) -> pd.Series:
    """Simple moving average over a window of n bars. Causal (NaN until warm)."""
    return series.rolling(n).mean()
