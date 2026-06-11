"""Minimal end-to-end: synthetic data -> a tiny strategy -> stats."""
from barforge import run_backtest, summarize, make_ohlc, Strategy, Side


class EveryNBars(Strategy):
    risk_pct = 0.01
    max_bars = 10

    def __init__(self, n: int = 20):
        self.n = n

    def prepare(self, df, ctx):
        self.c = df["Close"].to_numpy()

    def on_bar(self, i):
        if i % self.n == 0:
            c = self.c[i]
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": c * 0.99, "tp": c * 1.02, "ttl_bars": 1}
        return None


def run():
    df = make_ohlc(n=500, seed=7)
    trades, stats = run_backtest(df, EveryNBars())
    return summarize(trades, risk_pct=0.01, stats=stats)


if __name__ == "__main__":
    print(run())
