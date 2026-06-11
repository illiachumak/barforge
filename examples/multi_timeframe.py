"""Multi-timeframe: gate exec-TF entries on a higher-TF trend, lookahead-free."""
import numpy as np

from barforge import (run_backtest, summarize, make_ohlc, resample,
                      align_higher_tf, Strategy, Side)


class HtfGated(Strategy):
    risk_pct = 0.01
    max_bars = 30

    def prepare(self, df, ctx):
        self.c = df["Close"].to_numpy()
        self.htf_close = ctx["htf"]["Close"].to_numpy()
        self.rng = (df["High"] - df["Low"]).rolling(5).mean().to_numpy()

    def on_bar(self, i):
        if i < 5 or not np.isfinite(self.rng[i]) or self.rng[i] <= 0:
            return None
        if not np.isfinite(self.htf_close[i]):
            return None
        c, r, htf = self.c[i], self.rng[i], self.htf_close[i]
        if c > htf:
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": c - r, "tp": c + 2 * r, "ttl_bars": 1}
        if c < htf:
            return {"side": Side.SHORT, "type": "market", "price": None,
                    "sl": c + r, "tp": c - 2 * r, "ttl_bars": 1}
        return None


def run():
    exec_df = make_ohlc(n=3000, seed=5, tf="5min")
    htf = resample(exec_df, "1h")
    ctx = {"htf": align_higher_tf(exec_df, htf)}
    trades, stats = run_backtest(exec_df, HtfGated(), ctx=ctx)
    return summarize(trades, risk_pct=0.01, stats=stats)


if __name__ == "__main__":
    print(run())
