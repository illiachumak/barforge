"""Developing-HTF backtest engine.

Runs higher-timeframe (HTF) strategy logic while the current HTF bar DEVELOPS
step-by-step from lower-timeframe (LTF) bars. The strategy is written in HTF
terms and treats the developing (not-yet-closed) last bar exactly like a closed
bar; the engine substitutes it for the last HTF row and advances it one LTF bar
at a time. Execution (fills, SL/TP, costs) happens on the LTF timeline.

Reduces EXACTLY to run_backtest when the LTF period equals the HTF period.
"""
from __future__ import annotations

import pandas as pd

from .resample import resample, _rule


def developing_bars(df_ltf: pd.DataFrame, htf_rule: str) -> pd.DataFrame:
    """For each LTF bar, the HTF bar as developed so far within its bucket.

    Columns: bucket_time (HTF open label), devOpen (bucket's first open, fixed),
    devHigh (running cummax), devLow (running cummin), devClose (current LTF
    close), n_sub (count of LTF bars so far in the bucket). Causal: row t depends
    only on LTF bars <= t. At the last LTF bar of a bucket, devO/H/L/C equals the
    closed HTF bar from resample(df_ltf, htf_rule)."""
    label = df_ltf.index.floor(_rule(htf_rule))
    out = pd.DataFrame(index=df_ltf.index)
    out["bucket_time"] = label
    out["devOpen"] = df_ltf.groupby(label)["Open"].transform("first")
    out["devHigh"] = df_ltf.groupby(label)["High"].cummax()
    out["devLow"] = df_ltf.groupby(label)["Low"].cummin()
    out["devClose"] = df_ltf["Close"].to_numpy()
    out["n_sub"] = df_ltf.groupby(label).cumcount() + 1
    return out
