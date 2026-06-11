"""SMA crossover — demonstrates the full API on a strategy that nets ~0 after
costs. This is intentionally NOT an edge: it shows the order lifecycle and the
honest reality that a naive signal does not beat fees + slippage."""
import numpy as np
import pandas as pd

from barforge import run_backtest, summarize, make_ohlc, Strategy, Side


class SmaCross(Strategy):
    risk_pct = 0.01
    max_bars = 50

    def __init__(self, fast=10, slow=30, atr_n=14, stop_mult=2.0, tp_mult=2.0):
        self.fast = fast
        self.slow = slow
        self.atr_n = atr_n
        self.stop_mult = stop_mult
        self.tp_mult = tp_mult

    def prepare(self, df, ctx):
        c = df["Close"]
        self.c = c.to_numpy()
        self.fast_ma = c.rolling(self.fast).mean().to_numpy()
        self.slow_ma = c.rolling(self.slow).mean().to_numpy()
        tr = (df["High"] - df["Low"]).to_numpy()
        self.atr = pd.Series(tr).rolling(self.atr_n).mean().to_numpy()

    def on_bar(self, i):
        if i < self.slow + 1 or not np.isfinite(self.atr[i]) or self.atr[i] <= 0:
            return None
        up = self.fast_ma[i] > self.slow_ma[i] and self.fast_ma[i - 1] <= self.slow_ma[i - 1]
        dn = self.fast_ma[i] < self.slow_ma[i] and self.fast_ma[i - 1] >= self.slow_ma[i - 1]
        c, a = self.c[i], self.atr[i]
        if up:
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": c - self.stop_mult * a, "tp": c + self.tp_mult * a, "ttl_bars": 1}
        if dn:
            return {"side": Side.SHORT, "type": "market", "price": None,
                    "sl": c + self.stop_mult * a, "tp": c - self.tp_mult * a, "ttl_bars": 1}
        return None


def run():
    df = make_ohlc(n=3000, seed=3)
    trades, stats = run_backtest(df, SmaCross())
    return summarize(trades, risk_pct=0.01, stats=stats)


if __name__ == "__main__":
    s = run()
    print(f"trades={s['n']}  EV={s['ev_R']:+.3f}R  total={s['total_R']:+.1f}R")
