"""Lookahead-free higher-timeframe alignment for the barforge engine.

`align_higher_tf` reindexes a higher-TF OHLCV frame onto the execution frame's
index so that the row at exec-bar `t` holds the most recent htf bar that is
ALREADY COMPLETED when exec-bar `t` opens, i.e. `htf.close_time <= t` (the exec
bar's open_time). This is the only way to consume htf context without leaking
the still-forming htf bar that overlaps the current exec bar.

We need explicit close_time for the htf frame. OHLCV frames in this repo are
indexed by `open_time`; the htf bar that opens at `o` closes at `o + tf` (one
full htf period later). We infer the period from the median index spacing.
"""
from __future__ import annotations

import pandas as pd


def _infer_period(idx: pd.DatetimeIndex) -> pd.Timedelta:
    if len(idx) < 2:
        raise ValueError("need >=2 rows to infer timeframe period")
    return pd.Timedelta(pd.Series(idx).diff().dropna().median())


def align_higher_tf(df_exec: pd.DataFrame, df_htf: pd.DataFrame,
                    suffix: str | None = None) -> pd.DataFrame:
    """Reindex `df_htf` onto `df_exec.index`, lookahead-free.

    Row at exec open_time `t` = the last htf bar whose CLOSE time is `<= t`.
    Returns a frame with the same index as `df_exec`; columns are the htf
    columns (optionally suffixed). Rows before the first completed htf bar are
    NaN. merge_asof on close_time guarantees no future htf bar is seen.
    """
    period = _infer_period(df_htf.index)
    htf = df_htf.copy()
    # close_time = open_time + one period (bar covers [open, open+period))
    htf["__close_time"] = htf.index + period
    htf = htf.sort_values("__close_time")

    left = pd.DataFrame(index=df_exec.index).reset_index()
    left.columns = ["__exec_open"]
    left = left.sort_values("__exec_open")

    merged = pd.merge_asof(
        left, htf.reset_index(drop=True),
        left_on="__exec_open", right_on="__close_time",
        direction="backward",          # last htf bar with close_time <= exec open
        allow_exact_matches=True,       # htf closing exactly at exec open IS done
    )
    merged = merged.set_index("__exec_open")
    merged.index.name = df_exec.index.name
    out = merged.drop(columns=["__close_time"])
    if suffix:
        out = out.add_suffix(suffix)
    return out
