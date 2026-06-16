# examples/developing_htf.py
"""Developing-HTF demo on SYNTHETIC data.

A 12/21 EMA "touch" strategy: decide on the daily (HTF) structure but enter
intraday on 15min (LTF) bars. Only goes long while the daily 12 EMA is above the
21 EMA (uptrend) and the developing daily bar has dipped to touch the 12 EMA.
This is a demo of the API, not a tuned strategy.
"""
from __future__ import annotations

from barforge import (
    make_ohlc, run_developing_htf_backtest, ema, summarize, Side,
)
import pandas as pd


class EmaTouchLong:
    risk_pct = 0.01
    feature_window = 300
    max_bars = 96  # time stop in LTF bars (96 x 15min = 1 day)

    def features(self, H: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=H.index)
        out["ema12"] = ema(H["Close"], 12)
        out["ema21"] = ema(H["Close"], 21)
        return out

    def on_bar(self, i: int):
        f = self.feat
        d = self.df
        if i < 21:
            return None
        e12 = float(f["ema12"].iloc[i]); e21 = float(f["ema21"].iloc[i])
        low = float(d["Low"].iloc[i]); close = float(d["Close"].iloc[i])
        # uptrend + developing low has reached down to the 12 EMA = a "touch"
        if e12 > e21 and low <= e12 <= close:
            sl = e21                      # stop below the slower EMA
            if sl >= e12:
                return None
            tp = close + 2.0 * (close - sl)
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": sl, "tp": tp, "ttl_bars": 1}
        return None


# Run at module level so `runpy.run_path` can capture `trades` in the namespace.
# 15min LTF bars across ~60 days.
df_ltf = make_ohlc(n=4 * 24 * 60, seed=7, tf="15min", start="2024-01-01")
trades, stats = run_developing_htf_backtest(df_ltf, "1d", EmaTouchLong())
print(f"trades={len(trades)} stats={stats}")
print(summarize(trades) if trades else "no trades")
